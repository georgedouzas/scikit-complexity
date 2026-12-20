"""
# Toy firm investment

The toy system of Bargigli and co-authors: every firm invests in proportion to its last profit, produces in
proportion to its capital, and sells at a random price, and a firm whose net worth turns negative is replaced by a
small entrant. Investment out of random profits makes capital grow multiplicatively, so the firms become extremely
unequal in size, with a heavy, power-law tail, and aggregate production grows as the largest firms pull away.
"""

# %%
# A thousand firms start with capital and net worth 1, an investment accelerator `gamma = 1.1`, productivity
# `phi = 0.1`, and the interest rate `r = 0.1`, and trade for 250 periods. An observable added to the system measures
# the share of all capital held by the largest 1 percent of firms, which the blueprint shows climbing from 1 percent
# as a few lucky firms pull away.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.analysis import distribution, fit_law
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

OBSERVABLES = (Observable('production', group='firms', kind='sum', variable='Y'),)


class InvestingFirmView(AgentViewProtocol, Protocol):
    """Firm as its rule sees it.

    It holds its states `A`, `K`, `Z`, `B`, `Y`, and `P`.
    """

    A: float
    K: float
    Z: float
    B: float
    Y: float
    P: float


class InvestingFirmElement(Element):
    """Firm of the toy business-cycle system.

    It invests a share of its last profit and sells at a random price. Every period the firm invests `I = gamma * Z`,
    accumulates capital `K = K + I`, produces `Y = phi * K`, borrows `B = max(K - A, 0)`, sells at the price
    `P = pbar + 2 U(0, 1)`, earns `Z = P * Y - r * K`, and adds the profit to its net worth `A`. A firm whose net worth
    turns negative is replaced by an entrant with `A = K = 1` and `Z = 0`. The investment holds `gamma`, `phi`, `r`,
    and `pbar`.

    Args:
        label:
            The label of the agent or group.

        A:
            The initial net worth.

        K:
            The initial capital.

        Z:
            The initial profit.

        B:
            The initial debt.

        Y:
            The initial production.

        P:
            The initial price.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        A: object = 1.0,
        K: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        Z: object = 0.0,
        B: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        Y: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        P: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.A = A
        self.K = K
        self.Z = Z
        self.B = B
        self.Y = Y
        self.P = P


class InvestmentInteraction(Interaction):
    """Investment rule of the firms of the toy business-cycle system.

    Every period a firm invests `I = gamma * Z`, accumulates capital `K = K + I`, produces `Y = phi * K`, borrows
    `B = max(K - A, 0)`, sells at the random price `P = pbar + 2 U(0, 1)`, earns `Z = P * Y - r * K`, and adds the
    profit to its net worth `A`. A firm whose net worth turns negative is replaced by an entrant with `A = K = 1` and
    `Z = 0`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of firms.

        gamma:
            The investment accelerator.

        phi:
            The productivity of capital.

        r:
            The interest rate.

        pbar:
            The constant part of the price.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.1,
        phi: Annotated[float, RealSet.open(0, oo)] = 0.1,
        r: Annotated[float, RealSet.open(0, oo)] = 0.1,
        pbar: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.phi = phi
        self.r = r
        self.pbar = pbar

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the period of every firm as its rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._invest)]

    def _invest(self, agent: InvestingFirmView, system: SystemView) -> None:
        """Run one period of a firm, and replace it by an entrant when its net worth turns negative.

        Args:
            agent:
                The firm.

            system:
                The system view of the rule.
        """
        agent.K = agent.K + system.get_parameter('gamma') * agent.Z
        agent.Y = system.get_parameter('phi') * agent.K
        agent.B = max(agent.K - agent.A, 0.0)
        agent.P = system.get_parameter('pbar') + 2.0 * float(system.random_state.random())
        agent.Z = agent.P * agent.Y - system.get_parameter('r') * agent.K
        agent.A = agent.A + agent.Z
        if agent.A < 0:
            agent.Z = 0.0
            agent.K = 1.0
            agent.A = 1.0


class ToyFirmInvestmentSystem(BaseSystem):
    """Heterogeneous firms that invest out of past profits and sell at random prices.

    Firms enter and exit. The firms start with net worth and capital 1 and a profit drawn from `pbar + 2 U(0, 1)`, as in
    the toy system of Bargigli et al. in Caiani et al. (2016, sect. 2.1). Aggregate production fluctuates as bankrupt
    firms are replaced. The system has the group `firms` and the aggregate production `production`.

    Args:
        n_firms:
            The number of firms.

        gamma:
            The investment accelerator.

        phi:
            The productivity of capital.

        r:
            The interest rate.

        pbar:
            The constant part of the price.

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
        - Caiani et al. 2016
        - Delli Gatti et al. 2010
    """

    _topics = ('business cycle', 'agents', 'firms')

    def __init__(
        self,
        *,
        n_firms: int = 100,
        gamma: float = 1.1,
        phi: float = 0.1,
        r: float = 0.1,
        pbar: float = 0.01,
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
        self.gamma = gamma
        self.phi = phi
        self.r = r
        self.pbar = pbar

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        profits = self.pbar + 2.0 * check_random_state(self.random_state).random(self.n_firms)
        firms = InvestingFirmElement(
            'firms',
            Z=profits,
            n_members=self.n_firms,
        )
        investment = InvestmentInteraction(
            'investment',
            target='firms',
            gamma=self.gamma,
            phi=self.phi,
            r=self.r,
            pbar=self.pbar,
        )
        return System(
            self.label,
            elements=[firms],
            interactions=[investment],
            solver=MesaSolver(activation='sequential'),
        )


SYSTEM = 'toy_firm_investment'
N_FIRMS, STEPS = 1000, 250


def top_share(capital):
    """Return the share of the capital held by the largest 1 percent of firms."""
    return float(np.sort(capital)[-len(capital) // 100 :].sum() / capital.sum())


system = ToyFirmInvestmentSystem(n_firms=N_FIRMS, random_state=0)
top = Observable('top_share', group='firms', variable='K', kind=top_share)
observables = [*system.prepare().observables_, top]
whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/top_share',
        name='capital share of the top 1%',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    system.set_params(observables=observables, random_state=0).prepare().simulate(horizon=STEPS, observers=[observer])
)

# %%
# Firm sizes and concentration
# ----------------------------
# Each period multiplies a firm's capital by `1 + gamma (phi P - r)` with a uniform random price `P`, a Gibrat process
# whose resets of bankrupt firms keep the small firms coming. The complementary cumulative distribution of the final
# capital should have a power-law tail, which a maximum-likelihood fit locates, and the share of the capital held by
# the largest 1 percent of firms should keep growing while aggregate production rises.

capital = trajectory.get_agents('firms', STEPS).values['K']
fit = fit_law(capital)
ccdf = distribution(capital, kind='ccdf')
values, probabilities = ccdf.support, ccdf.survival
tail = values >= fit.minimum
anchor = probabilities[tail][0]
fig, (sizes, concentration) = plt.subplots(1, 2, figsize=(10, 4))
sizes.loglog(values, probabilities, label='simulation')
sizes.loglog(
    values[tail],
    anchor * (values[tail] / fit.minimum) ** (1 - fit.exponent),
    'k--',
    lw=0.8,
    label=f'power law, alpha = {fit.exponent:.2f}',
)
sizes.set_xlabel('capital K')
sizes.set_ylabel('P(K > k)')
sizes.set_title(f'Firm sizes after {STEPS} periods')
sizes.legend()
concentration.plot(trajectory.times, trajectory.get_values('top_share'), label='capital share of the top 1%')
concentration.set_xlabel('period')
concentration.set_ylabel('capital share of the largest 1%')
concentration.set_title('Capital concentrates as production grows')
production = concentration.twinx()
production.plot(trajectory.times[1:], trajectory.get_values('production')[1:], color='C1')
production.set_ylabel('aggregate production', color='C1')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, every firm produces in proportion to its capital, stays solvent, and sums to
# the aggregate production, and the investment holds the productivity `phi`.

check_system(ToyFirmInvestmentSystem(n_firms=N_FIRMS, random_state=0))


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


trajectory = _run(
    ToyFirmInvestmentSystem(n_firms=50, random_state=0).prepare().system_,
    100,
    observables=ToyFirmInvestmentSystem(random_state=0).prepare().observables_,
)
for frame in (1, 50, 100):
    firms = _agents(trajectory, 'firms', frame)
    assert np.allclose(firms['Y'], 0.1 * firms['K'])
    assert np.all(firms['A'] >= 0)
    assert np.all(firms['B'] >= 0)
    assert math.isclose(trajectory.get_values('production')[frame], firms['Y'].sum(), rel_tol=1e-6)

composite = ToyFirmInvestmentSystem(n_firms=10, random_state=0).prepare().system_
assert composite.get_params()['investment__phi'] == 0.1
firms = _agents(_run(composite.set_params(investment__phi=0.3), 3), 'firms', 3)
assert np.allclose(firms['Y'], 0.3 * firms['K'])
