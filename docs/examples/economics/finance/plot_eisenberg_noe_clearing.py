"""
# Eisenberg-Noe clearing

Banks owe each other payments, and a bank that cannot pay in full pays what it has, which leaves its creditors short
in turn. The clearing vector of Eisenberg and Noe is the set of payments consistent with all these shortfalls, the
fixed point of proportional payments that the system reaches round by round.
"""

# %%
# Fifty banks with random liabilities and exponential external assets start by promising full payments. The default
# blueprint shows the total shortfall and the number of defaulting banks round by round.

import math
from collections.abc import Mapping, Sequence
from typing import ClassVar, cast

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

from shared.checks import check_system
from shared.economics.banking import DEFAULTED, BalanceSheetElement, BalanceSheetView
from shared.economics.policy import PolicyRuleInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class PaymentClearingInteraction(PolicyRuleInteraction[SystemView]):
    """Clearing of interbank payments of Eisenberg and Noe.

    It iterates `p <- min(p_bar, e + Pi^T p)`. Every step every bank pays the smaller of what it owes,
    `p_bar_i = sum_j L_ij`, and what it has, its external assets plus the payments it receives, which its debtors make
    in proportion to their liabilities, `Pi_ij = L_ij / p_bar_i`. From full payments the iteration falls to the greatest
    clearing vector, and a bank that pays less than it owes defaults.

    Args:
        label:
            The label of the clearing.

        rule:
            Unused, since the clearing overrides `_act`.

        phase:
            The phase the clearing acts in, or `None` for the default phase.

        banks:
            The path of the group of banks.

        liabilities:
            The interbank liabilities, `liabilities[i][j]` owed by bank `i` to bank `j`.
    """

    _reports: ClassVar[tuple[str, ...]] = ('shortfall', 'defaults')

    def __init__(
        self,
        label: str,
        *,
        rule: None = None,
        phase: str | None = None,
        banks: Role,
        liabilities: Sequence[Sequence[float]] = (),
    ) -> None:
        super().__init__(label, rule=rule, phase=phase)
        self.banks = banks
        self.liabilities = liabilities

    def _act(self, system: SystemView) -> None:
        """Make one round of payments and record the shortfall and the defaults.

        Args:
            system:
                The system view of the clearing.
        """
        banks = sorted(cast(list[BalanceSheetView], system.get_agents('banks')), key=lambda bank: bank.id)
        matrix = np.asarray(self.liabilities, dtype=float)
        owed = matrix.sum(axis=1)
        shares = np.divide(matrix, owed[:, None], out=np.zeros_like(matrix), where=owed[:, None] > 0)
        payments = np.array([bank.payment for bank in banks])
        external = np.array([bank.external for bank in banks])
        payments = np.minimum(owed, external + shares.T @ payments)
        equity = external + shares.T @ payments - payments
        defaulted = payments < owed * (1 - 1e-12)
        for bank, paid, value, flag in zip(banks, payments, equity, defaulted, strict=True):
            bank.payment, bank.equity, bank.status = float(paid), float(value), float(DEFAULTED * flag)
        system.report('shortfall', float(np.sum(owed - payments)))
        system.report('defaults', float(defaulted.sum()))


class EisenbergNoeClearingSystem(BaseSystem):
    """The clearing of interbank payments of Eisenberg and Noe.

    It is a fixed point of proportional payments. Bank `i` owes `L_ij` to bank `j`, `p_bar_i` in all, and holds external
    assets `e_i`. A clearing vector pays `p_i = min(p_bar_i, e_i + sum_j Pi_ji p_j)`, every bank paying in full or all
    it has, its debtors paying in proportion `Pi_ij = L_ij / p_bar_i`, the liquidity contagion of Bardoscia et al.
    (2021, Section 3.1). Every step is one round of the iteration from full payments, which falls monotonically to the
    greatest clearing vector, the solution of the linear programme `max sum_i p_i` with `p <= p_bar` and
    `p <= e + Pi^T p`. Without a given network the liabilities are random and the external assets are small for a few
    banks.

    The system has the group `banks` of the payments `banks.payment`, and the clearing `clearing`, whose reporters are
    the total unpaid liabilities `clearing.shortfall` and the number of defaulting banks `clearing.defaults`.

    Args:
        liabilities:
            The interbank liabilities, or `None` for a random network.

        external:
            The external assets of every bank, or `None` for random ones.

        n_banks:
            The number of banks of a random network.

        density:
            The probability of a liability between two banks of a random network.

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
        - Eisenberg and Noe 2001
    """

    _topics = ('systemic risk', 'network', 'clearing', 'payments', 'fixed point', 'agents')

    def __init__(
        self,
        *,
        liabilities: Sequence[Sequence[float]] | None = None,
        external: Sequence[float] | None = None,
        n_banks: int = 50,
        density: float = 0.1,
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
        self.external = external
        self.n_banks = n_banks
        self.density = density

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        if self.liabilities is None or self.external is None:
            rng = check_random_state(self.random_state)
            links = rng.random((self.n_banks, self.n_banks)) < self.density
            np.fill_diagonal(links, val=False)
            matrix = links * rng.uniform(1.0, 10.0, (self.n_banks, self.n_banks))
            assets = rng.exponential(5.0, self.n_banks)
        else:
            matrix, assets = np.asarray(self.liabilities, dtype=float), np.asarray(self.external, dtype=float)
        banks = BalanceSheetElement('banks', external=assets, payment=matrix.sum(axis=1), n_members=len(matrix))
        clearing = PaymentClearingInteraction('clearing', banks='banks', liabilities=matrix.tolist())
        return System(self.label, elements=[banks], interactions=[clearing])


SYSTEM = 'eisenberg_noe_clearing'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = EisenbergNoeClearingSystem(random_state=0).prepare().simulate(horizon=30, observers=[observer])

# %%
# The fixed point as a linear programme
# -------------------------------------
# The greatest clearing vector maximizes the total payment subject to `p <= p_bar` and `p <= e + Pi^T p`. The payments
# the iteration reaches should lie on the diagonal against the solution of that programme by SciPy.

system = EisenbergNoeClearingSystem(random_state=0)
composite = system.prepare().system_
matrix = np.asarray(composite.interactions[0].liabilities)
external = composite.elements[0].external
owed = matrix.sum(axis=1)
shares = np.divide(matrix, owed[:, None], out=np.zeros_like(matrix), where=owed[:, None] > 0)
size = len(owed)
solution = linprog(
    -np.ones(size),
    A_ub=np.eye(size) - shares.T,
    b_ub=external,
    bounds=list(zip(np.zeros(size), owed, strict=True)),
)
payments = trajectory.get_agents('banks', len(trajectory.times) - 1).values['payment']
fig, (rounds, check) = plt.subplots(1, 2, figsize=(10, 4))
rounds.plot(trajectory.times[1:], trajectory.get_values('clearing.shortfall')[1:])
rounds.set_xlabel('round')
rounds.set_ylabel('total shortfall')
rounds.set_title('The iteration from full payments')
check.plot(solution.x, payments, 'o')
check.plot([0, owed.max()], [0, owed.max()], 'k:', lw=0.8)
check.set_xlabel('payment of the linear programme')
check.set_ylabel('payment of the iteration')
check.set_title('The iteration reaches the clearing vector')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, and the payments reach the greatest clearing vector, the solution of the linear
# programme of Eisenberg and Noe, defaulting only banks that are short.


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


check_system(EisenbergNoeClearingSystem(random_state=0))

built = EisenbergNoeClearingSystem(random_state=0).prepare().system_
clearing = _run(built, 60)
matrix = np.asarray(built.interactions[0].liabilities)
external = built.elements[0].external
owed = matrix.sum(axis=1)
shares = np.divide(matrix, owed[:, None], out=np.zeros_like(matrix), where=owed[:, None] > 0)
size = len(owed)
solution = linprog(
    -np.ones(size),
    A_ub=np.eye(size) - shares.T,
    b_ub=external,
    bounds=list(zip(np.zeros(size), owed, strict=True)),
)
payments = _agents(clearing, 'banks', 60)['payment']
assert np.allclose(payments, solution.x, rtol=1e-6, atol=1e-6)
assert np.all(np.diff(clearing.get_values('clearing.shortfall')[1:]) >= -1e-9)
assert clearing.get_values('clearing.defaults')[-1] > 0
