"""
# Stock-flow consistent monetary economy

Money circulates between households, firms, and a bank as deposits. Every payment is a flow, one sector's outflow and
another's inflow, and only lending and repayment create and destroy money. The economy settles where loans, deposits,
and sales stop changing.
"""

# %%
# The economy starts with 60 in household deposits, 20 in firm deposits, 10 in bank funds, and 50 in loans, and runs
# for 100 periods. A conservation monitor checks at every period that the total money changes only by lending minus
# repayment. The blueprint shows the deposits of the three sectors together with the loans of the firms.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import loops
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity, Role

SOLVER = RungeKuttaSolver(method='euler', dt=1.0)


class FirmsElement(Element):
    """Firms sector, with its deposits, its loans, and the sales of the last period.

    It pays wages and profits at the shares the circuit holds.

    Args:
        label:
            The label of the sector.

        deposits:
            The deposits of the firms, which are money.

        loans:
            The loans of the firms.

        sales:
            The sales of the last period.
    """

    def __init__(
        self,
        label: str,
        *,
        deposits: Annotated[object, RealSet.closed_open(0, oo), Quantity('money')] = 20.0,
        loans: Annotated[object, RealSet.closed_open(0, oo)] = 50.0,
        sales: Annotated[object, RealSet.closed_open(0, oo)] = 40.0,
    ) -> None:
        super().__init__(label)
        self.deposits = deposits
        self.loans = loans
        self.sales = sales


class HouseholdsElement(Element):
    """Households sector, whose deposits are money.

    It consumes out of its wages and its deposits at the propensities the circuit holds.

    Args:
        label:
            The label of the sector.

        deposits:
            The deposits of the households.
    """

    def __init__(
        self,
        label: str,
        *,
        deposits: Annotated[object, RealSet.closed_open(0, oo), Quantity('money')] = 60.0,
    ) -> None:
        super().__init__(label)
        self.deposits = deposits


class MonetaryBankElement(Element):
    """Bank of a stock-flow consistent economy, whose own funds are money.

    It lends and charges interest at the rates the circuit holds.

    Args:
        label:
            The label of the bank.

        deposits:
            The own funds of the bank.
    """

    def __init__(
        self,
        label: str,
        *,
        deposits: Annotated[object, RealSet.closed_open(0, oo), Quantity('money')] = 10.0,
    ) -> None:
        super().__init__(label)
        self.deposits = deposits


class CircuitInteraction(Interaction):
    """Circuit of money between households, firms, and a bank, one period per step.

    The flows of a period between the deposits of the sectors are consumption, wages, interest, dividends, and profits,
    lending from the environment, and repayments to it, at the shares and rates of the circuit. Every flow is labelled,
    so the trajectory records it.

    Args:
        label:
            The label of the circuit.

        households:
            The path of the households.

        firms:
            The path of the firms.

        bank:
            The path of the bank.

        alpha_income:
            The propensity of the households to consume out of wages.

        alpha_wealth:
            The propensity of the households to consume out of deposits.

        wage_share:
            The share of sales the firms pay as wages.

        interest:
            The interest rate on loans per period.

        payout:
            The share of the bank's funds paid out as dividends per period.

        distribution:
            The share of the firms' deposits distributed as profits per period.

        credit:
            The new loans per unit of sales.

        repayment:
            The share of loans repaid per period.
    """

    def __init__(
        self,
        label: str,
        *,
        households: Role,
        firms: Role,
        bank: Role,
        alpha_income: Annotated[float, RealSet.closed_open(0, oo)] = 0.6,
        alpha_wealth: Annotated[float, RealSet.closed_open(0, oo)] = 0.4,
        wage_share: Annotated[float, RealSet.closed_open(0, oo)] = 0.7,
        interest: Annotated[float, RealSet.closed_open(0, oo)] = 0.03,
        payout: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        distribution: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        credit: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        repayment: Annotated[float, RealSet.closed_open(0, oo)] = 0.08,
    ) -> None:
        super().__init__(label)
        self.households = households
        self.firms = firms
        self.bank = bank
        self.alpha_income = alpha_income
        self.alpha_wealth = alpha_wealth
        self.wage_share = wage_share
        self.interest = interest
        self.payout = payout
        self.distribution = distribution
        self.credit = credit
        self.repayment = repayment

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flows of a period between the deposits of the sectors as the laws.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        s = context
        households, firms, bank = (
            s.get_value(f'{label}.deposits') for label in (self.households, self.firms, self.bank)
        )
        sales, loans = s.get_value(f'{self.firms}.sales'), s.get_value(f'{self.firms}.loans')
        flows = [
            ({households: -1, firms: +1}, self._get_consumption(s.get_value, households, sales), 'consumption'),
            ({firms: -1, households: +1}, s.get_value('wage_share') * sales, 'wages'),
            ({firms: -1, bank: +1}, s.get_value('interest') * loans, 'interest'),
            ({bank: -1, households: +1}, s.get_value('payout') * bank, 'dividends'),
            ({firms: -1, households: +1}, s.get_value('distribution') * firms, 'profits'),
            ({firms: +1}, self._get_lending(s.get_value, sales), 'lending'),
            ({firms: -1}, s.get_value('repayment') * loans, 'repayments'),
        ]
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=target, rate=amount, label=flow) for target, amount, flow in flows
        ]

    @staticmethod
    def _get_consumption(read: Callable[[str], Expression], deposits: Expression, sales: Expression) -> Expression:
        """Return the consumption of a period.

        It is a share of the wages and a share of the deposits of the households, at the propensities `read` gives.
        """
        return read('alpha_income') * read('wage_share') * sales + read('alpha_wealth') * deposits

    @staticmethod
    def _get_lending(read: Callable[[str], Expression], sales: Expression) -> Expression:
        """Return the new loans of a period, in proportion to the sales of the firms at the credit `read` gives."""
        return read('credit') * sales


class StockFlowConsistentEconomySystem(BaseSystem):
    """A stock-flow consistent economy.

    It is a closed circuit of money between households, firms, and a bank. Money is the deposits of the three sectors,
    tagged as the quantity `money`, and every transaction of a period is a flow, so each payment is one sector's outflow
    and another's inflow. Households consume a share `alpha_income` of their wages and a share `alpha_wealth` of their
    deposits, firms pay the wage share of last period's sales and the interest on their loans, and distribute a share of
    their deposits as profits, and the bank pays out a share of its funds as dividends. Lending creates money and
    repayment destroys it, the only flows with the environment, so the total money changes exactly by lending minus
    repayment, in the spirit of the systems of Godley and Lavoie (2007) and the balance sheets of Caiani et al. (2016).
    Loans approach `credit * sales / repayment` and sales settle where the stocks stop growing. The circuit moves the
    money of a period, and the interactions `loans` and `sales` set the loans and the sales of the firms.

    The system has the deposits `households.deposits`, `firms.deposits`, and `bank.deposits`, the loans `firms.loans`,
    the sales `firms.sales`, the flows `circuit.consumption`, `circuit.wages`, `circuit.interest`, `circuit.dividends`,
    and `circuit.profits` between the sectors, the flows `firms.lending` and `firms.repayments` with the environment,
    and the net money created `__boundary.money`.

    Args:
        household_deposits:
            The initial deposits of the households.

        firm_deposits:
            The initial deposits of the firms.

        bank_deposits:
            The initial own funds of the bank.

        loans:
            The initial loans of the firms.

        sales:
            The sales of the previous period.

        alpha_income:
            The propensity to consume out of wages.

        alpha_wealth:
            The propensity to consume out of deposits.

        wage_share:
            The share of sales paid as wages.

        interest:
            The interest rate on loans per period.

        payout:
            The share of the bank's funds paid out as dividends per period.

        distribution:
            The share of the firms' deposits distributed to households as profits per period.

        credit:
            The new loans per unit of sales.

        repayment:
            The share of loans repaid per period.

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
        - Godley and Lavoie 2007
        - Caiani et al. 2016
    """

    _topics = ('stocks and flows', 'stock-flow consistent', 'money', 'discrete map')

    def __init__(
        self,
        *,
        household_deposits: float = 60.0,
        firm_deposits: float = 20.0,
        bank_deposits: float = 10.0,
        loans: float = 50.0,
        sales: float = 40.0,
        alpha_income: float = 0.6,
        alpha_wealth: float = 0.4,
        wage_share: float = 0.7,
        interest: float = 0.03,
        payout: float = 0.5,
        distribution: float = 0.3,
        credit: float = 0.1,
        repayment: float = 0.08,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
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
        self.household_deposits = household_deposits
        self.firm_deposits = firm_deposits
        self.bank_deposits = bank_deposits
        self.loans = loans
        self.sales = sales
        self.alpha_income = alpha_income
        self.alpha_wealth = alpha_wealth
        self.wage_share = wage_share
        self.interest = interest
        self.payout = payout
        self.distribution = distribution
        self.credit = credit
        self.repayment = repayment

    @staticmethod
    def _get_next_loans(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the loans of the firms after a period.

        The new loans are added and the repayments taken, at the credit and the repayment of the circuit.
        """
        loans, circuit = s.get_value('firms.loans'), lambda name: s.get_value(f'circuit.{name}')
        lending = CircuitInteraction._get_lending(circuit, s.get_value('firms.sales'))
        return [DynamicLaw(target=loans, update=loans + lending - s.get_value('circuit.repayment') * loans)]

    @staticmethod
    def _get_next_sales(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the sales of the firms of a period.

        The sales are the consumption of the households at the shares of the circuit.
        """
        return [
            DynamicLaw(
                target=s.get_value('firms.sales'),
                update=CircuitInteraction._get_consumption(
                    lambda name: s.get_value(f'circuit.{name}'),
                    s.get_value('households.deposits'),
                    s.get_value('firms.sales'),
                ),
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        return System(
            self.label,
            components=[
                HouseholdsElement('households', deposits=self.household_deposits),
                FirmsElement('firms', deposits=self.firm_deposits, loans=self.loans, sales=self.sales),
                MonetaryBankElement('bank', deposits=self.bank_deposits),
                CircuitInteraction(
                    'circuit',
                    households='households',
                    firms='firms',
                    bank='bank',
                    alpha_income=self.alpha_income,
                    alpha_wealth=self.alpha_wealth,
                    wage_share=self.wage_share,
                    interest=self.interest,
                    payout=self.payout,
                    distribution=self.distribution,
                    credit=self.credit,
                    repayment=self.repayment,
                ),
                Interaction('loans', laws=self._get_next_loans),
                Interaction(
                    'sales',
                    laws=self._get_next_sales,
                ),
            ],
        )


SYSTEM = 'stock_flow_consistent_economy'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/',
        contents=['/households/deposits', '/firms/deposits', '/bank/deposits', '/firms/loans'],
        name='deposits of the sectors and loans',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    StockFlowConsistentEconomySystem()
    .prepare()
    .simulate(horizon=np.arange(101), observers=[observer, ConservationObserver()])
)

# %%
# Money changes only at the boundary
# ----------------------------------
# The total of the deposits should change each period by exactly the new loans minus the repayments, since the
# households, the firms, and the bank only pay each other. The transaction-flow matrix of a period lists every flow
# with its outflow and inflow, so its rows sum to zero.

times = np.asarray(trajectory.times)
money = (
    trajectory.get_values('households.deposits')
    + trajectory.get_values('firms.deposits')
    + trajectory.get_values('bank.deposits')
)
created = trajectory.get_values('firms.lending') - trajectory.get_values('firms.repayments')
matrix = loops(trajectory, kind='flow-matrix', kind_params={'frame': 10})
fig, (totals, table) = plt.subplots(1, 2, figsize=(11, 4))
totals.plot(times, money - money[0], label='change of total money')
totals.plot(times[1:], np.cumsum(created[:-1]), '--', color='black', label='cumulative lending - repayment')
totals.set_xlabel('period')
totals.set_ylabel('money')
totals.set_title('Money is created and destroyed only by the bank')
totals.legend()
image = table.imshow(
    matrix.matrix,
    cmap='coolwarm',
    vmin=-np.abs(matrix.matrix).max(),
    vmax=np.abs(matrix.matrix).max(),
)
table.set_xticks(range(len(matrix.holders)), [holder.split('.')[0] for holder in matrix.holders], rotation=30)
table.set_yticks(range(len(matrix.flows)), [flow.split('.')[1] for flow in matrix.flows])
table.set_title('Transaction-flow matrix at period 10')
fig.colorbar(image, ax=table)
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the money of the sectors changes only by the net lending of the
# environment, and the circuit holds its shares and rates, so loans fall without new credit.

check_system(StockFlowConsistentEconomySystem(), observers=[ConservationObserver()])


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


trajectory = StockFlowConsistentEconomySystem().prepare().simulate(horizon=np.arange(21.0))
money = sum(trajectory.get_values(f'{sector}.deposits') for sector in ('households', 'firms', 'bank'))
np.testing.assert_allclose(np.diff(money), np.diff(trajectory.get_values('firms.loans')), rtol=1e-9, atol=1e-9)

built = StockFlowConsistentEconomySystem(credit=0.2, alpha_income=0.7).prepare().system_
params = built.get_params()
assert (params['circuit__credit'], params['circuit__alpha_income']) == (0.2, 0.7)
loans = built.set_params(circuit__credit=0.0).prepare().simulate(horizon=np.arange(6.0)).get_values('firms.loans')
assert np.all(np.diff(loans) < 0)
