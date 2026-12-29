"""
# Household demand

A thousand households with unequal budgets buy food. With Cobb-Douglas preferences each spends a fixed share of its
budget on food whatever the price, so the market demand curve is a hyperbola. With budget shares and own-price
elasticities that differ by income, as in practical demand modelling, a rise in the price changes the expenditure of
the rich and the poor differently.
"""

# %%
# The budgets follow a shifted exponential law with a mean of 100, and the price of food rises by 10 percent a step
# from 1, for 10 steps. The default blueprint shows the total demand and expenditure of the Cobb-Douglas households.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, PerMember, Role, check_random_state

DEMANDS = ('cobb-douglas', 'elasticity')
FOOD_SHARES = (0.15, 0.13, 0.12, 0.10, 0.08)
FOOD_ELASTICITIES = (-0.6, -0.6, -0.5, -0.4, -0.3)
OBSERVABLES = (
    Observable('total_demand', group='households', variable='demand', kind='sum'),
    Observable('total_expenditure', group='households', variable='expenditure', kind='sum'),
    Observable('mean_utility', group='households', variable='utility', kind='mean'),
)


class BudgetHouseholdElement(Element):
    """Household with a budget that buys a good at a rising price.

    `HouseholdDemandInteraction` raises the price by the change it holds and sets the demand, the expenditure, and the
    utility from the budget, the budget share, and the elasticity of every household, which it holds too.

    Args:
        label:
            The label of the agent or group.

        demand:
            The demand for the good.

        expenditure:
            The expenditure on the good.

        utility:
            The Cobb-Douglas utility of the good and the composite good bought.

        price:
            The price of the good.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        demand: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        expenditure: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        utility: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        price: Annotated[object, RealSet.open(0, oo)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.demand = demand
        self.expenditure = expenditure
        self.utility = utility
        self.price = price


class HouseholdDemandInteraction(Interaction):
    """Demand of households for a good whose price rises by a share every step.

    With the demand `'cobb-douglas'` the household maximizes `A^alpha B^(1 - alpha)` against a composite good `B` of
    price 1, so it buys `A = alpha m / p` and spends the share `alpha` of its budget `m` on the good. With the demand
    `'elasticity'` it spends the budget share `alpha` at the initial price `p0` and its demand changes with its
    own-price elasticity, `A = (alpha m / p0) (p / p0)^elasticity`. The demand, the expenditure, and the utility are at
    the new price.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of households.

        kind:
            The demand, `'cobb-douglas'` or `'elasticity'`.

        change:
            The relative rise of the price every step.

        initial_price:
            The price at the start, from which the demand of `'elasticity'` changes.

        budget:
            The budget `m` of every household.

        alpha:
            The budget share of the good of every household, the exponent of the Cobb-Douglas utility.

        elasticity:
            The own-price elasticity of the demand of every household.

    Raises:
        ValidationError:
            The demand is unknown, raised by `prepare`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        kind: str = 'cobb-douglas',
        change: Annotated[float, RealSet.open(-1, oo)] = 0.1,
        initial_price: Annotated[float, RealSet.open(0, oo)] = 1.0,
        budget: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 100.0,
        alpha: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed(0, 1)] = 0.1,
        elasticity: Annotated[npt.ArrayLike, PerMember('target')] = -1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.kind = kind
        self.change = change
        self.initial_price = initial_price
        self.budget = budget
        self.alpha = alpha
        self.elasticity = elasticity

    def _get_demand(self, s: SimpleNamespace, price: Expression) -> Expression:
        """Return the demand of the household at a price.

        Args:
            s:
                The view of the interaction, which reads its own budget, share, and elasticity.

            price:
                The price.

        Returns:
            demand:
                The demand for the good.
        """
        if self.kind == 'cobb-douglas':
            return s.get_value('alpha') * s.get_value('budget') / price
        return (
            s.get_value('alpha')
            * s.get_value('budget')
            / s.get_value('initial_price')
            * (price / s.get_value('initial_price')) ** s.get_value('elasticity')
        )

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The demand is unknown.
        """
        super()._check()
        if self.kind not in DEMANDS:
            error_msg = f'The demand of {self.label!r} is {self.kind!r}. Use one of {DEMANDS}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rise of the price and the demand, expenditure, and utility at the new price as the laws.

        Args:
            context:
                The namespace of the households.
        """
        super()._prepare(context)
        state = {
            name: context.get_value(f'{self.target}.{name}') for name in ('price', 'demand', 'expenditure', 'utility')
        }
        price = state['price'] * (1 + context.get_value('change'))
        demand = self._get_demand(context, price)
        rest = context.get_value('budget') - price * demand
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=state['price'], update=price),
            DynamicLaw(target=state['demand'], update=demand),
            DynamicLaw(target=state['expenditure'], update=price * demand),
            DynamicLaw(
                target=state['utility'],
                update=demand ** context.get_value('alpha') * rest ** (1 - context.get_value('alpha')),
            ),
        ]


class HouseholdDemandSystem(BaseSystem):
    """Hamill and Gilbert's heterogeneous households.

    Their demand for food traces a curve as its price rises. Every household has a budget drawn from an exponential law
    shifted right by a minimum and normalized to a mean of 100, which gives a Gini coefficient of about a third and a
    P90/P10 ratio just over 4, and a budget share of food drawn around the mean of its budget quintile, from 15 percent
    for the poorest to 8 percent for the richest. Every step the price rises by the share `change`, from 1. With the
    Cobb-Douglas utility of Section 3.2 of Hamill and Gilbert (2016) the demand is `alpha m / p`, the own-price
    elasticity is -1, the expenditure stays the same, and the poorest lose the most utility. With the practical model of
    Section 3.3 the households also have own-price elasticities drawn around the means of their quintiles, from -0.6 to
    -0.3, so a price rise of 10 percent lowers the demand by about 4.4 percent and raises the expenditure by about 5.1
    percent, more for the richest.

    The system has the group `households` of the demands `households.demand`, the expenditures `households.expenditure`,
    the utilities `households.utility`, and the prices `households.price`. The observables of the system are
    `total_demand`, `total_expenditure`, and `mean_utility`.

    Args:
        n_households:
            The number of households.

        demand:
            `'cobb-douglas'` for the utility model, `'elasticity'` for the practical model.

        shares:
            The mean budget share of the good of every budget quintile, from the poorest.

        share_deviation:
            The standard deviation of the budget shares within a quintile.

        elasticities:
            The mean own-price elasticity of every budget quintile, from the poorest.

        elasticity_deviation:
            The standard deviation of the elasticities within a quintile.

        minimum:
            The shift of the exponential law of the budgets before normalization.

        change:
            The relative rise of the price every step.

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
        - Hamill and Gilbert 2016
    """

    _topics = ('demand', 'heterogeneity', 'agents', 'price elasticity', 'income distribution', 'discrete map')

    def __init__(
        self,
        *,
        n_households: int = 1000,
        demand: str = 'cobb-douglas',
        shares: Sequence[float] = FOOD_SHARES,
        share_deviation: float = 0.02,
        elasticities: Sequence[float] = FOOD_ELASTICITIES,
        elasticity_deviation: float = 0.1,
        minimum: float = 100 / 3,
        change: float = 0.1,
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
        self.n_households = n_households
        self.demand = demand
        self.shares = shares
        self.share_deviation = share_deviation
        self.elasticities = elasticities
        self.elasticity_deviation = elasticity_deviation
        self.minimum = minimum
        self.change = change

    def _check(self) -> None:
        """Raise an error for a demand the system cannot take.

        Raises:
            ValidationError:
                The demand is unknown, named in the message.
        """
        super()._check()
        if self.demand not in DEMANDS:
            error_msg = f'The demand of the system {self.label!r} must be one of {DEMANDS}, not {self.demand!r}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _get_budgets(n_households: int, minimum: float, rng: np.random.Generator) -> Array:
        """Return budgets drawn from an exponential law shifted right by the minimum.

        They are normalized to a mean of 100.
        """
        draws = minimum + rng.exponential(1.0, n_households) * (100.0 - minimum)
        return draws * 100.0 / draws.mean()

    @staticmethod
    def _draw_by_quintile(budgets: Array, means: Sequence[float], deviation: float, rng: np.random.Generator) -> Array:
        """Return normal draws around the mean of the budget quintile of every household."""
        quintiles = np.minimum((np.argsort(np.argsort(budgets)) * 5) // len(budgets), 4)
        return np.asarray(means, dtype=float)[quintiles] + deviation * rng.normal(size=len(budgets))

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        rng = check_random_state(self.random_state)
        budgets = self._get_budgets(self.n_households, self.minimum, rng)
        alphas = np.clip(self._draw_by_quintile(budgets, self.shares, self.share_deviation, rng), 0.0, 1.0)
        slopes = (
            self._draw_by_quintile(budgets, self.elasticities, self.elasticity_deviation, rng)
            if self.demand == 'elasticity'
            else -1.0
        )
        quantities = alphas * budgets
        households = BudgetHouseholdElement(
            'households',
            demand=quantities,
            expenditure=quantities,
            utility=quantities**alphas * (budgets - quantities) ** (1 - alphas),
            n_members=self.n_households,
        )
        demand = HouseholdDemandInteraction(
            'demand',
            target='households',
            kind=self.demand,
            change=self.change,
            budget=budgets,
            alpha=alphas,
            elasticity=slopes,
        )

        return System(self.label, components=[households, demand])


SYSTEM = 'household_demand'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
utility = HouseholdDemandSystem(random_state=0).prepare().simulate(horizon=10, observers=[observer])
practical = HouseholdDemandSystem(demand='elasticity', random_state=0).prepare().simulate(horizon=1)

# %%
# Demand curves and who pays for a price rise
# -------------------------------------------
# The Cobb-Douglas demand curve should follow `sum(alpha m) / p`, with a constant expenditure. With the elasticities
# of Box 3.6, a price rise of 10 percent should lower the demand by about 4 percent and raise the expenditure by about
# 5 percent, by more in the richer quintiles, whose elasticities are smaller.

prices = utility.get_values('households.price')[:, 0]
budgets = practical.get_values('demand.budget')[0]
change = practical.get_values('households.expenditure')[1] / practical.get_values('households.expenditure')[0] - 1
quintiles = np.minimum((np.argsort(np.argsort(budgets)) * 5) // len(budgets), 4)
fig, (curve, quintile) = plt.subplots(1, 2, figsize=(10, 4))
curve.plot(utility.get_values('total_demand'), prices, 'o-', label='simulation')
curve.plot(utility.get_values('total_demand')[0] / prices, prices, 'k--', lw=0.8, label='sum(alpha m) / p')
curve.set_xlabel('total demand for food')
curve.set_ylabel('price of food')
curve.set_title('Cobb-Douglas demand curve')
curve.legend()
quintile.bar(range(1, 6), [100 * change[quintiles == q].mean() for q in range(5)])
quintile.set_xlabel('budget quintile, from the poorest')
quintile.set_ylabel('change of expenditure on food (%)')
quintile.set_title('A price rise of 10 percent with elasticities')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, Cobb-Douglas demand has unit elasticity and hurts the poorest most, the
# practical elasticities match box 3.6, and the demand holds the price change and the budgets of the households.

check_system(HouseholdDemandSystem(random_state=0))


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
    configured = _configured(system, observables=observables, random_state=0)
    return configured.prepare().simulate(_horizon(until, dt))


def _totals(demand):
    """Return a run of one price rise of 10 percent under a demand."""
    system = HouseholdDemandSystem(demand=demand, random_state=0).prepare().system_
    return _run(system, 1, observables=HouseholdDemandSystem(random_state=0).prepare().observables_)


totals = _totals('cobb-douglas')
demand, expenditure = totals.get_values('total_demand'), totals.get_values('total_expenditure')
budgets = totals.get_values('demand.budget')[0]
assert math.isclose(demand[1] / demand[0], 1 / 1.1, rel_tol=1e-6)
assert math.isclose(expenditure[1], expenditure[0], rel_tol=1e-6)
assert abs(expenditure[0] / budgets.sum() - 0.103) <= 0.005
loss = 1 - totals.get_values('households.utility')[1] / totals.get_values('households.utility')[0]
poorest, richest = budgets < np.quantile(budgets, 0.2), budgets > np.quantile(budgets, 0.8)
assert loss[poorest].mean() > loss[richest].mean()

totals = _totals('elasticity')
demand, expenditure = totals.get_values('total_demand'), totals.get_values('total_expenditure')
assert -0.05 < demand[1] / demand[0] - 1 < -0.035
assert 0.045 < expenditure[1] / expenditure[0] - 1 < 0.06

with expect_error(ValidationError, "demand of the system 'model'"):
    HouseholdDemandSystem(demand='linear', label='model', random_state=0).prepare()

built = HouseholdDemandSystem(random_state=0).prepare().system_
assert built.get_params()['demand__change'] == 0.1
raised = _run(built.set_params(demand__change=0.5), 1)
assert np.allclose(raised.get_values('households.price')[-1], 1.5, rtol=1e-6, atol=1e-12)

built = HouseholdDemandSystem(n_households=4, random_state=0).prepare().system_
assert np.shape(built.get_params()['demand__budget']) == (4,)
budgeted = _run(built.set_params(demand__budget=200.0, demand__alpha=0.5), 1)
assert np.allclose(budgeted.get_values('households.expenditure')[-1], np.full(4, 100.0), rtol=1e-6, atol=1e-12)
