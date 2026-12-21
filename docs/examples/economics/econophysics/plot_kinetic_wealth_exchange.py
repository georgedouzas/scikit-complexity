"""
# Kinetic wealth exchange

Agents who trade random shares of their pooled wealth end up with an exponential, Boltzmann-Gibbs distribution of
wealth. When every agent saves a fraction of its wealth out of each trade, the poor become rare and the distribution
turns into a Gamma distribution with a most probable wealth above zero, and when agents may go into debt the
exponential shifts to the debt limit.
"""

# %%
# Five hundred agents start with one unit of wealth each and make, on average, two trades per step. The first run
# saves nothing. The blueprint shows the variance of wealth, which grows from zero to the variance of the exponential
# distribution with mean one, which is one.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy import stats

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import pairs, transfer
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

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
    """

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


SYSTEM = 'kinetic_wealth_exchange'
STEPS = 150

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/variance', name='variance of wealth', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = KineticWealthExchangeSystem(n_agents=500, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Stationary distributions
# ------------------------
# Chakraborti and Chakrabarti's trades with saving propensity `lambda` lead to a distribution close to the Gamma
# distribution of shape `n = 1 + 3 lambda / (1 - lambda)` and mean one, the exponential for `lambda = 0`. Dragulescu
# and Yakovenko's fixed-amount trades with debt limit `d` lead to the exponential of temperature `<w> + d`, shifted to
# `-d`. The histograms of the final wealth should follow these curves.


def final_wealth(**options):
    """Return the final wealth of every agent of a run."""
    system = KineticWealthExchangeSystem(n_agents=500, **options, random_state=0)
    trajectory = system.prepare().simulate(horizon=STEPS)
    return trajectory.get_agents('traders', STEPS).values['wealth']


grid = np.linspace(0, 5, 200)
fig, (saving_axis, debt_axis) = plt.subplots(1, 2, figsize=(10, 4))
samples = {0.0: trajectory.get_agents('traders', STEPS).values['wealth']}
samples |= {saving: final_wealth(saving=saving) for saving in (0.5, 0.8)}
for (saving, wealth), color in zip(samples.items(), ['C0', 'C1', 'C2'], strict=True):
    shape = 1 + 3 * saving / (1 - saving)
    saving_axis.hist(wealth, bins=40, range=(0, 5), density=True, alpha=0.4, color=color)
    saving_axis.plot(grid, stats.gamma.pdf(grid, shape, scale=1 / shape), color=color, label=f'lambda = {saving}')
saving_axis.set_xlabel('wealth w')
saving_axis.set_ylabel('density')
saving_axis.set_title('Saving: Gamma laws of shape 1 + 3 lambda / (1 - lambda)')
saving_axis.legend()
debt = 1.0
wealth = final_wealth(debt=debt, amount=0.25)
temperature = wealth.mean() + debt
shifted = np.linspace(-debt, 10, 200)
debt_axis.hist(wealth, bins=40, density=True, alpha=0.4)
debt_axis.plot(shifted, np.exp(-(shifted + debt) / temperature) / temperature, color='black', label='exp(-(w + d) / T)')
debt_axis.axvline(-debt, color='grey', linestyle=':', label='debt limit')
debt_axis.set_xlabel('wealth w')
debt_axis.set_title(f'Debt limit d = {debt}: shifted exponential, T = {temperature:.1f}')
debt_axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. Without saving the wealth is exponential, with saving it is Gamma of shape
# `1 + 3 lambda / (1 - lambda)`, and with a debt limit it is the shifted exponential of temperature `<w> + d`.


check_system(KineticWealthExchangeSystem(n_agents=500, random_state=0))

exponential = samples[0.0]
assert math.isclose(exponential.mean(), 1.0, rel_tol=1e-6)
assert math.isclose(exponential.var(), 1.0, rel_tol=0.3)
assert math.isclose(np.mean(exponential < np.log(2)), 0.5, abs_tol=0.06)
gamma = samples[0.5]
assert math.isclose(gamma.var(), 1 / (1 + 3 * 0.5 / (1 - 0.5)), rel_tol=0.2)
assert np.mean(gamma < 0.1) < 0.01

indebted = KineticWealthExchangeSystem(n_agents=500, debt=1.0, amount=0.25, random_state=0).prepare()
indebted = indebted.simulate(horizon=300).get_agents('traders', 300).values['wealth']
assert indebted.min() >= -1.0
assert math.isclose(np.mean(indebted < 0), 1 - np.exp(-1 / 2.0), abs_tol=0.07)
assert math.isclose(indebted.std(), 2.0, rel_tol=0.2)
