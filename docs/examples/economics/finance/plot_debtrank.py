"""
# DebtRank

A bank in distress loses part of its equity, and the banks that lent to it lose part of theirs in proportion to their
exposure. DebtRank follows this distress through the network of interbank loans, letting each bank pass it on only
once, and measures the share of the economic value of the system that ends up at risk. A few central banks can put
much more of the system at risk than their own size suggests.
"""

# %%
# Fifty banks lend to each other with probability 0.1, and the bank with the largest DebtRank defaults at the start.
# The blueprint shows the economic value at risk, which climbs round by round and stops once every reached bank has
# passed its distress on.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

UNDISTRESSED = 0
DISTRESSED = 1
INACTIVE = 2


class InterbankView(AgentViewProtocol, Protocol):
    """Bank as the cascade sees it.

    It holds its distress `h` and its `status`.
    """

    h: float
    status: float


class InterbankElement(Element):
    """Bank of the DebtRank cascade.

    It holds its level of distress and its state. The cascade holds its economic value.

    Args:
        label:
            The label of the agent or group.

        h:
            The level of distress, between 0 and 1, where 1 is default.

        status:
            0 for undistressed, 1 for distressed, and 2 for inactive.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        h: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        status: Annotated[object, NN] = float(UNDISTRESSED),
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.h = h
        self.status = status


class DebtRankCascadeInteraction(Interaction):
    """Synchronous spread of distress over the distressed banks `j`.

    The distress follows `h_i = min(1, h_i + sum_j W_ji h_j)`. A bank whose distress becomes positive turns distressed,
    and a distressed bank turns inactive after one step, so every bank passes its distress on once.

    Args:
        label:
            The label of the interaction.

        banks:
            The path of the group of banks.

        impact:
            The impact matrix, `impact[i][j]` the relative loss of `j` when `i` defaults.

        value:
            The economic value of every bank, its share of all interbank lending.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        banks: Role,
        impact: Sequence[Sequence[float]] = (),
        value: Annotated[npt.ArrayLike, PerMember('banks'), RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.banks = banks
        self.impact = impact
        self.value = value

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rules of the system as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._spread)]

    def _spread(self, system: SystemView) -> None:
        """Advance the distress and the states of every bank by one step.

        Args:
            system:
                The system.
        """
        banks = sorted(cast(list[InterbankView], system.get_agents('banks')), key=lambda bank: bank.id)
        h = np.array([bank.h for bank in banks])
        status = np.array([bank.status for bank in banks])
        distressed = status == DISTRESSED
        new_h = np.minimum(1.0, h + np.asarray(self.impact, dtype=float).T @ (h * distressed))
        hit = (status == UNDISTRESSED) & (new_h > 0)
        new_status = np.where(distressed, INACTIVE, np.where(hit, DISTRESSED, status))
        for bank, level, code in zip(banks, new_h, new_status, strict=True):
            bank.h, bank.status = float(level), float(code)


def _get_value_at_risk(s: SimpleNamespace) -> float:
    """Return the distress of a bank weighted by its economic value, which the cascade holds."""
    return float(s.h * s.cascade.value)


OBSERVABLES = (Observable('value_at_risk', _get_value_at_risk, group='banks', kind='sum'),)


class DebtrankSystem(BaseSystem):
    """The DebtRank cascade of distress from a set of banks.

    The distress spreads through their interbank loans. `liabilities[i][j]` is the loan from bank `j` to bank `i`, which
    `j` loses when `i` defaults, and the impact of `i` on `j` is `min(1, liabilities[i][j] / capital[j])`. The banks in
    `distressed` start with distress `psi`. The DebtRank is the final value at risk minus the initial one. The system
    has the group `banks`, the economic value `cascade.value` of every bank, and the distress weighted by it
    `value_at_risk`.

    Args:
        liabilities:
            The interbank liabilities, or `None` for a random network of `n_banks` banks.

        capital:
            The capital of every bank, or `None` for random capitals.

        distressed:
            The indices of the banks distressed at the start.

        psi:
            The initial distress of those banks, where 1 is default.

        n_banks:
            The number of banks of a random network.

        density:
            The probability of a loan between two banks of a random network.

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

    Attributes:
        liabilities_:
            The interbank liabilities the cascade uses, given or drawn, set by `prepare`.

        capital_:
            The capital of every bank the cascade uses, given or drawn, set by `prepare`.

    References:
        - Thurner et al. 2018
        - Battiston et al. 2012
    """

    _topics = ('systemic risk', 'network', 'contagion', 'agents')

    def __init__(
        self,
        *,
        liabilities: Sequence[Sequence[float]] | None = None,
        capital: Sequence[float] | None = None,
        distressed: Sequence[int] = (0,),
        psi: float = 1.0,
        n_banks: int = 10,
        density: float = 0.3,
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
        self.liabilities = liabilities
        self.capital = capital
        self.distressed = distressed
        self.psi = psi
        self.n_banks = n_banks
        self.density = density

    @staticmethod
    def _get_random_exposures(n_banks: int, density: float, rng: np.random.Generator) -> tuple[Array, Array]:
        """Return random interbank liabilities and capitals of a given density of links."""
        links = rng.random((n_banks, n_banks)) < density
        np.fill_diagonal(links, val=False)
        liabilities = links * rng.uniform(1.0, 10.0, (n_banks, n_banks))
        capital = rng.uniform(5.0, 20.0, n_banks)
        return liabilities, capital

    @staticmethod
    def _get_impact(liabilities: Array, capital: Array) -> Array:
        """Return the impact matrix `W_ij = min(1, M_ij / C_j)` of a default of `i` on `j`."""
        return np.minimum(1.0, np.asarray(liabilities, dtype=float) / np.asarray(capital, dtype=float)[None, :])

    @staticmethod
    def _get_economic_values(liabilities: Array) -> Array:
        """Return the economic value of every bank, its share of all interbank lending."""
        lent = np.asarray(liabilities, dtype=float).sum(axis=0)
        return lent / lent.sum()

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        if self.liabilities is None or self.capital is None:
            matrix, capitals = self._get_random_exposures(
                self.n_banks,
                self.density,
                check_random_state(self.random_state),
            )
        else:
            matrix, capitals = np.asarray(self.liabilities, dtype=float), np.asarray(self.capital, dtype=float)
        self.liabilities_, self.capital_ = matrix, capitals
        size = len(matrix)
        h = np.zeros(size)
        h[list(self.distressed)] = self.psi
        status = np.where(h > 0, DISTRESSED, UNDISTRESSED).astype(float)
        banks = InterbankElement('banks', h=h, status=status, n_members=size)
        return System(
            self.label,
            elements=[banks],
            interactions=[
                DebtRankCascadeInteraction(
                    'cascade',
                    banks='banks',
                    impact=self._get_impact(matrix, capitals).tolist(),
                    value=self._get_economic_values(matrix),
                ),
            ],
        )


SYSTEM = 'debtrank'
N_BANKS, DENSITY, ROUNDS = 50, 0.1, 10


def cascade(bank):
    """Return the trajectory of the cascade from the default of one bank."""
    system = DebtrankSystem(n_banks=N_BANKS, density=DENSITY, distressed=(bank,), random_state=0)
    return system.prepare().simulate(horizon=ROUNDS)


def debtrank(trajectory):
    """Return the DebtRank of a cascade, the final value at risk minus the initial one."""
    return trajectory.get_values('value_at_risk')[-1] - trajectory.get_values('value_at_risk')[0]


ranks = np.array([debtrank(cascade(bank)) for bank in range(N_BANKS)])
system = DebtrankSystem(
    n_banks=N_BANKS,
    density=DENSITY,
    distressed=(int(ranks.argmax()),),
    random_state=0,
)
whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/value_at_risk', name='value at risk', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=ROUNDS)

# %%
# DebtRank of every bank
# ----------------------
# Battiston and co-authors iterate `h_j <- min(1, h_j + sum_i W_ij h_i)` over the banks `i` distressed in the previous
# round, after which those banks become inactive, and sum `h_j v_j` over the banks. The same iteration written
# directly with the impact matrix `W` should give the DebtRank the system computes for every bank, and comparing the
# DebtRank with the economic value `v_i` of the defaulting bank shows which banks matter more than their size.


def direct(impact, values, bank):
    """Return the DebtRank of one bank by the iteration of Battiston and co-authors."""
    h, status = np.zeros(len(values)), np.zeros(len(values))
    h[bank], status[bank] = 1.0, 1
    while (status == 1).any():
        active = status == 1
        h = np.minimum(1.0, h + impact.T @ (h * active))
        status = np.where(active, 2, np.where((status == 0) & (h > 0), 1, status))
    return h @ values - values[bank]


impact = np.asarray(system.prepare().system_.interactions[0].impact)
values = np.asarray(trajectory.get_values('cascade.value')[0])
fig, (check, importance) = plt.subplots(1, 2, figsize=(10, 4))
check.plot(ranks, [direct(impact, values, bank) for bank in range(N_BANKS)], 'o')
check.plot([0, ranks.max()], [0, ranks.max()], 'k:', lw=0.8)
check.set_xlabel('DebtRank of the system')
check.set_ylabel('DebtRank of the direct iteration')
check.set_title('The cascade matches the DebtRank iteration')
importance.plot(values, ranks, 'o')
importance.set_xlabel('economic value v of the defaulting bank')
importance.set_ylabel('DebtRank')
importance.set_title('Systemic impact beyond size')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. DebtRank on two banks matches the hand computation, a random network ends with
# every bank inactive or undistressed, and the drawn exposures given back repeat the cascade.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, dt=None, observables=(), invariants=None):
    """Return the trajectory of a system with its observables and invariants, seeded with 0 unless it holds a seed."""
    settings = {name: value for name, value in {'observables': observables, 'invariants': invariants}.items() if value}
    if system.get_params(deep=False).get('random_state') is None:
        settings['random_state'] = 0
    return system.set_params(**settings).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of the agents of a group at a frame."""
    return trajectory.get_agents(group, frame).values


check_system(DebtrankSystem(n_banks=N_BANKS, density=DENSITY, distressed=(int(ranks.argmax()),), random_state=0))

observables = DebtrankSystem(random_state=0).prepare().observables_
pair = DebtrankSystem(liabilities=[[0.0, 5.0], [0.0, 0.0]], capital=[10.0, 10.0], random_state=0)
pair = _run(pair.prepare().system_, 5, observables=observables)
assert np.allclose(_agents(pair, 'banks', 5)['h'], [1.0, 0.5])
assert math.isclose(pair.get_values('value_at_risk')[-1] - pair.get_values('value_at_risk')[0], 0.5, rel_tol=1e-6)
network = _run(DebtrankSystem(random_state=0).prepare().system_, 10, observables=observables)
assert np.all(np.diff(network.get_values('value_at_risk')) >= 0)
assert network.get_values('value_at_risk')[-1] <= 1.0
assert set(_agents(network, 'banks', 10)['status'].tolist()) <= {0.0, 2.0}

drawn = DebtrankSystem(random_state=1).prepare()
assert drawn.liabilities_.shape == (10, 10)
assert drawn.capital_.shape == (10,)
given = DebtrankSystem(liabilities=drawn.liabilities_.tolist(), capital=drawn.capital_.tolist(), random_state=1)
first, second = drawn.simulate(horizon=10), given.prepare().simulate(horizon=10)
for frame in range(len(first.times)):
    np.testing.assert_array_equal(_agents(first, 'banks', frame)['h'], _agents(second, 'banks', frame)['h'])
