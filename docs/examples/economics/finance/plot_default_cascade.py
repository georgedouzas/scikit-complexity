"""
# Default cascade

Banks lend to each other, and when one bank's losses exhaust its equity it defaults and its creditors write off their
claims on it, which can default them in turn. On random networks the cascades are large only in a window of
intermediate connectivity: sparse networks do not carry the shock far, and dense ones spread it too thin.
"""

# %%
# Two hundred and fifty banks of the network of Gai and Kapadia, with a fifth of their assets lent to four other
# banks on average and capital of 4 percent, see the external assets of one bank wiped out. The default blueprint shows
# the number of defaults round by round.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.economics.banking import DEFAULTED, DEFAULTING, SOLVENT, BalanceSheetElement, BalanceSheetView
from shared.economics.policy import PolicyRuleInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state


class DefaultCascadeInteraction(PolicyRuleInteraction[SystemView]):
    """Synchronous cascade of defaults.

    The creditors of a defaulting bank write off their claims on it. Every step the banks that defaulted in the last
    step pass their losses on: every creditor `j` of a defaulting bank `i` loses `(1 - recovery) L_ij` of its equity,
    and a solvent bank whose equity falls below the threshold defaults.

    Args:
        label:
            The label of the cascade.

        rule:
            Unused, since the cascade overrides `_act`.

        phase:
            The phase the cascade acts in, or `None` for the default phase.

        banks:
            The path of the group of banks.

        liabilities:
            The interbank liabilities, `liabilities[i][j]` owed by bank `i` to bank `j`.

        threshold:
            The equity below which a bank defaults.

        recovery:
            The share of a claim on a defaulted bank that its creditor recovers.
    """

    _reports: ClassVar[tuple[str, ...]] = ('defaults', 'losses')

    def __init__(
        self,
        label: str,
        *,
        rule: None = None,
        phase: str | None = None,
        banks: Role,
        liabilities: Sequence[Sequence[float]] = (),
        threshold: float = 0.0,
        recovery: Annotated[float, RealSet.closed(0, 1)] = 0.0,
    ) -> None:
        super().__init__(label, rule=rule, phase=phase)
        self.banks = banks
        self.liabilities = liabilities
        self.threshold = threshold
        self.recovery = recovery

    def _act(self, system: SystemView) -> None:
        """Pass on the losses of the defaulting banks.

        Then default the banks below the threshold.

        Args:
            system:
                The system view of the cascade.
        """
        banks = sorted(cast(list[BalanceSheetView], system.get_agents('banks')), key=lambda bank: bank.id)
        status = np.array([bank.status for bank in banks])
        equity = np.array([bank.equity for bank in banks])
        defaulting = status == DEFAULTING
        losses = (1 - system.get_parameter('recovery')) * np.asarray(self.liabilities, dtype=float).T @ defaulting
        equity = equity - losses
        hit = (status == SOLVENT) & (equity < system.get_parameter('threshold'))
        status = np.where(defaulting, DEFAULTED, np.where(hit, DEFAULTING, status))
        for bank, value, code in zip(banks, equity, status, strict=True):
            bank.equity, bank.status = float(value), float(code)
        system.report('defaults', float(np.sum(status != SOLVENT)))
        system.report('losses', float(losses.sum()))


class DefaultCascadeSystem(BaseSystem):
    """A cascade of defaults through interbank exposures.

    It starts from a shock to the external assets of some banks. Banks are linked by contracts, `liabilities[i][j]` the
    amount bank `i` owes bank `j`. A bank whose equity falls below the threshold `h` defaults, and its creditors write
    off their claims on it, losing `(1 - R) L_ij` of their equity at the next step, which may default them in turn. This
    is the cascade of Thurner et al. (2018, Section 5.5.3.2), and with `h = 0` and the recovery rate `R = 0` it is the
    contagion on default of Gai and Kapadia (2010) as Bardoscia et al. (2021, Section 3.1) review it. The shocked banks
    lose the share `shock` of their external assets at the start. Without a given network, every bank has assets of 100,
    a fifth of them interbank claims split evenly over a random number of debtors of mean `degree`, and capital of 4
    percent, the network of Gai and Kapadia, whose cascades are large in a window of intermediate degrees and rare for
    sparse or dense networks.

    The system has the group `banks` and the cascade `cascade`, whose reporters are the number of defaulted banks
    `cascade.defaults` and the losses written off in the step `cascade.losses`.

    Args:
        liabilities:
            The interbank liabilities, or `None` for the random network of Gai and Kapadia.

        equity:
            The equity of every bank before the shock, or `None` for the capital of the random network.

        shocked:
            The indices of the banks whose external assets the shock hits.

        shock:
            The share of their external assets the shocked banks lose.

        threshold:
            The equity below which a bank defaults.

        recovery:
            The share of a claim on a defaulted bank that its creditor recovers.

        n_banks:
            The number of banks of the random network.

        degree:
            The mean number of debtors of a bank of the random network.

        interbank_share:
            The share of the assets of a bank of the random network that are interbank claims.

        capital_ratio:
            The capital of a bank of the random network as a share of its assets.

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
        - Thurner et al. 2018
        - Bardoscia et al. 2021
        - Gai and Kapadia 2010
    """

    _topics = ('systemic risk', 'network', 'contagion', 'default cascade', 'agents')

    def __init__(
        self,
        *,
        liabilities: Sequence[Sequence[float]] | None = None,
        equity: Sequence[float] | None = None,
        shocked: Sequence[int] = (0,),
        shock: float = 1.0,
        threshold: float = 0.0,
        recovery: float = 0.0,
        n_banks: int = 250,
        degree: float = 4.0,
        interbank_share: float = 0.2,
        capital_ratio: float = 0.04,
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
        self.liabilities = liabilities
        self.equity = equity
        self.shocked = shocked
        self.shock = shock
        self.threshold = threshold
        self.recovery = recovery
        self.n_banks = n_banks
        self.degree = degree
        self.interbank_share = interbank_share
        self.capital_ratio = capital_ratio

    @staticmethod
    def _get_gai_kapadia_network(
        n_banks: int,
        degree: float,
        interbank_share: float,
        capital_ratio: float,
        rng: np.random.Generator,
    ) -> tuple[Array, Array, Array]:
        """Return the liabilities, external assets, and capitals of a random network.

        The network is that of Gai and Kapadia. Every bank has assets of 100, of which the share `interbank_share` are
        claims split evenly over its debtors, links drawn with probability `degree / (n - 1)`, and capital of
        `capital_ratio` of its assets.
        """
        links = rng.random((n_banks, n_banks)) < degree / (n_banks - 1)
        np.fill_diagonal(links, val=False)
        debtors = links.sum(axis=0)
        claims = np.divide(100.0 * interbank_share, debtors, out=np.zeros(n_banks), where=debtors > 0)
        liabilities = np.asarray(links * claims[None, :], dtype=float)
        external = 100.0 - liabilities.sum(axis=0)
        capital = np.full(n_banks, 100.0 * capital_ratio)
        return liabilities, external, capital

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        if self.liabilities is None or self.equity is None:
            rng = check_random_state(self.random_state)
            matrix, external, capital = self._get_gai_kapadia_network(
                self.n_banks,
                self.degree,
                self.interbank_share,
                self.capital_ratio,
                rng,
            )
        else:
            matrix, capital = np.asarray(self.liabilities, dtype=float), np.asarray(self.equity, dtype=float)
            external = np.maximum(capital, 0.0)
        size = len(matrix)
        hit = np.zeros(size, dtype=bool)
        hit[list(self.shocked)] = True
        losses = np.where(hit, self.shock * external, 0.0)
        after = capital - losses
        status = np.where(after < self.threshold, DEFAULTING, SOLVENT).astype(float)
        banks = BalanceSheetElement('banks', external=external - losses, equity=after, status=status, n_members=size)
        cascade = DefaultCascadeInteraction(
            'cascade',
            banks='banks',
            liabilities=matrix.tolist(),
            threshold=self.threshold,
            recovery=self.recovery,
        )
        return System(self.label, elements=[banks], interactions=[cascade])


SYSTEM = 'default_cascade'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
DefaultCascadeSystem(random_state=0).prepare().simulate(horizon=30, observers=[observer])

# %%
# The window of contagion
# -----------------------
# Shocking one bank in each of five networks per mean degree, the share of runs with a cascade above 5 percent of the
# banks and the mean extent of the cascades should be near zero below a degree of 1, large between about 2 and 6, and
# near zero again for dense networks, as in Fig. 1 of Gai and Kapadia (2010). A recovery rate of 0.5 shrinks the window.

degrees = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
fig, axis = plt.subplots(figsize=(6, 4))
for recovery in (0.0, 0.5):
    extents = np.array(
        [
            [
                DefaultCascadeSystem(degree=degree, recovery=recovery, shocked=(seed,), random_state=seed)
                .prepare()
                .simulate(horizon=30)
                .get_values('cascade.defaults')[-1]
                / 250
                for seed in range(5)
            ]
            for degree in degrees
        ],
    )
    axis.plot(degrees, (extents > 0.05).mean(axis=1), 'o-', label=f'frequency, R = {recovery}')
    axis.plot(degrees, extents.mean(axis=1), 's--', label=f'mean extent, R = {recovery}')
axis.set_xlabel('mean degree')
axis.set_ylabel('share')
axis.set_title('Contagion window')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. A chain of exposures defaults bank by bank unless a recovery rate stops it, and
# cascades from one bank show the contagion window of Gai and Kapadia.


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


check_system(DefaultCascadeSystem(random_state=0))

chain = [[0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 0.0]]
full = _run(DefaultCascadeSystem(liabilities=chain, equity=[1.0, 4.0, 4.0], threshold=0.5, random_state=0), 5)
assert full.get_values('cascade.defaults')[-1] == 3
assert np.allclose(_agents(full, 'banks', 5)['equity'][1:], [-1.0, -1.0], rtol=1e-6, atol=1e-12)
partial = _run(
    DefaultCascadeSystem(liabilities=chain, equity=[1.0, 4.0, 4.0], threshold=0.5, recovery=0.5, random_state=0),
    5,
)
assert partial.get_values('cascade.defaults')[-1] == 1
assert math.isclose(_agents(partial, 'banks', 5)['equity'][1], 1.5, rel_tol=1e-6)


def _extent(degree):
    """Return the mean share of 250 banks that default after one bank fails, over six networks."""
    shares = [
        _run(DefaultCascadeSystem(degree=degree, random_state=seed, shocked=(seed,)), 30).get_values(
            'cascade.defaults',
        )[-1]
        for seed in range(6)
    ]
    return np.mean(shares) / 250


assert _extent(4.0) > 0.4
assert _extent(0.5) < 0.05
assert _extent(12.0) < 0.05
