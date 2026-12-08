"""Stock-flow consistent monetary economy of households, firms, and a bank."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw, UpdateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Quantity, Role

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

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import FirmsElement
        >>> FirmsElement('firms').loans
        50.0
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

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import HouseholdsElement
        >>> HouseholdsElement('households').deposits
        60.0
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

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import MonetaryBankElement
        >>> MonetaryBankElement('bank').deposits
        10.0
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

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import CircuitInteraction
        >>> CircuitInteraction('circuit', households='households', firms='firms', bank='bank').bank
        'bank'
    """

    _law_classes = (RateLaw,)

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
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s, households, firms, bank = context, context.households, context.firms, context.bank
        flows = [
            (
                {households.deposits: -1, firms.deposits: +1},
                self._get_consumption(s, households, firms),
                'consumption',
            ),
            ({firms.deposits: -1, households.deposits: +1}, s.wage_share * firms.sales, 'wages'),
            ({firms.deposits: -1, bank.deposits: +1}, s.interest * firms.loans, 'interest'),
            ({bank.deposits: -1, households.deposits: +1}, s.payout * bank.deposits, 'dividends'),
            ({firms.deposits: -1, households.deposits: +1}, s.distribution * firms.deposits, 'profits'),
            ({firms.deposits: +1}, self._get_lending(s, firms), 'lending'),
            ({firms.deposits: -1}, s.repayment * firms.loans, 'repayments'),
        ]
        self.laws_: list[BaseLaw] = [RateLaw(target, amount, label=flow) for target, amount, flow in flows]

    @staticmethod
    def _get_consumption(s: SimpleNamespace, households: SimpleNamespace, firms: SimpleNamespace) -> Expression:
        """Return the consumption of a period.

        It is a share of the wages and a share of the deposits of the households, at the propensities of `s`.
        """
        return s.alpha_income * s.wage_share * firms.sales + s.alpha_wealth * households.deposits

    @staticmethod
    def _get_lending(s: SimpleNamespace, firms: SimpleNamespace) -> Expression:
        """Return the new loans of a period, in proportion to the sales of the firms at the credit of `s`."""
        return s.credit * firms.sales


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

    `simulate()` runs to time 100 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import StockFlowConsistentEconomySystem
        >>> [element.label for element in StockFlowConsistentEconomySystem().prepare().system_.elements]
        ['households', 'firms', 'bank']
    """

    _horizon = np.arange(101.0)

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
    def _get_next_loans(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the loans of the firms after a period.

        The new loans are added and the repayments taken, at the credit and the repayment of the circuit.
        """
        firms, circuit = s.target, s.circuit
        lending = CircuitInteraction._get_lending(circuit, firms)
        return [UpdateLaw(firms.loans, firms.loans + lending - circuit.repayment * firms.loans)]

    @staticmethod
    def _get_next_sales(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the sales of the firms of a period.

        The sales are the consumption of the households at the shares of the circuit.
        """
        return [UpdateLaw(s.target.sales, CircuitInteraction._get_consumption(s.circuit, s.households, s.target))]

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        return System(
            self.label,
            elements=[
                HouseholdsElement('households', deposits=self.household_deposits),
                FirmsElement('firms', deposits=self.firm_deposits, loans=self.loans, sales=self.sales),
                MonetaryBankElement('bank', deposits=self.bank_deposits),
            ],
            interactions=[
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
                Interaction('loans', roles={'target': 'firms'}, laws=self._get_next_loans),
                Interaction(
                    'sales',
                    roles={'target': 'firms', 'households': 'households'},
                    laws=self._get_next_sales,
                ),
            ],
        )
