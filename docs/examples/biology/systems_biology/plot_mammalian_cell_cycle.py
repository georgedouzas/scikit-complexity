"""
# Boolean system of the mammalian cell cycle

With the growth signal CycD on, the ten proteins of the cell cycle leave the quiescent state and run through a cycle
of period 7, in which the cyclins E, A, and B rise and fall in turn.
"""

# %%
# The example builds `MammalianCellCycleSystem` and starts it from the quiescent state, Rb, p27, and Cdh1 on, with CycD
# switched on. The observer saves every step with the default blueprint, whose primary view is the time series of the
# proteins.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.systems_biology_boolean import Rule, ThreeGeneBooleanNetworkSystem
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

CELL_CYCLE_RULES: dict[str, tuple[tuple[str, ...], Rule]] = {
    'CycD': (('CycD',), lambda cycd: cycd),
    'Rb': (
        ('CycA', 'CycB', 'CycD', 'CycE', 'p27'),
        lambda cyca, cycb, cycd, cyce, p27: (not cyca and not cycb and not cycd and not cyce)
        or (p27 and not cycb and not cycd),
    ),
    'E2F': (
        ('Rb', 'CycA', 'CycB', 'p27'),
        lambda rb, cyca, cycb, p27: (not rb and not cyca and not cycb) or (p27 and not rb and not cycb),
    ),
    'CycE': (('E2F', 'Rb'), lambda e2f, rb: e2f and not rb),
    'CycA': (
        ('E2F', 'Rb', 'Cdc20', 'Cdh1', 'Ubc', 'CycA'),
        lambda e2f, rb, cdc20, cdh1, ubc, cyca: (e2f or cyca) and not rb and not cdc20 and not (cdh1 and ubc),
    ),
    'p27': (
        ('CycD', 'CycE', 'CycA', 'CycB', 'p27'),
        lambda cycd, cyce, cyca, cycb, p27: (not cycd and not cyce and not cyca and not cycb)
        or (p27 and not (cyce and cyca) and not cycb and not cycd),
    ),
    'Cdc20': (('CycB',), lambda cycb: cycb),
    'Cdh1': (
        ('CycA', 'CycB', 'Cdc20', 'p27'),
        lambda cyca, cycb, cdc20, p27: (not cyca and not cycb) or cdc20 or (p27 and not cycb),
    ),
    'Ubc': (
        ('Cdh1', 'Ubc', 'Cdc20', 'CycA', 'CycB'),
        lambda cdh1, ubc, cdc20, cyca, cycb: not cdh1 or (cdh1 and ubc and (cdc20 or cyca or cycb)),
    ),
    'CycB': (('Cdc20', 'Cdh1'), lambda cdc20, cdh1: not cdc20 and not cdh1),
}


CELL_CYCLE_START = ('CycD', 'Rb', 'p27', 'Cdh1')


class MammalianCellCycleSystem(BaseSystem):
    """The Boolean system of the mammalian cell cycle of Faure et al.

    It holds ten proteins updated synchronously.

    The rules are those printed by Raman for CycD, Rb, E2F, CycE, CycA, p27, Cdc20, Cdh1, UbcH10 (`Ubc`), and CycB. The
    growth signal CycD keeps its value. Without it the network rests in the quiescent state with Rb, p27, and Cdh1 on.
    With it the network leaves that state and runs through a cycle of period 7 in which the cyclins E, A, and B rise and
    fall in turn. A knocked-out protein stays off. The system has the values `<protein>.x`.

    Args:
        active:
            The proteins that are on at the start.

        knockouts:
            The proteins that are knocked out.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        ValidationError:
            A name is not one of the ten proteins.

    References:
        - Raman 2021
        - Faure et al. 2006
    """

    _topics = ('boolean network', 'cell cycle', 'discrete map', 'attractors', 'knock-out')

    def __init__(
        self,
        *,
        active: Sequence[str] = CELL_CYCLE_START,
        knockouts: Sequence[str] = (),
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
        self.active = active
        self.knockouts = knockouts

    def _build_system(self) -> System:
        """Return the system of the Boolean system of the mammalian cell cycle."""
        return ThreeGeneBooleanNetworkSystem._get_rule_network(
            self.label,
            CELL_CYCLE_RULES,
            self.active,
            self.knockouts,
        )


SYSTEM = 'mammalian_cell_cycle'
PROTEINS = ('CycD', 'Rb', 'E2F', 'CycE', 'CycA', 'p27', 'Cdc20', 'Cdh1', 'Ubc', 'CycB')

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = MammalianCellCycleSystem().prepare().simulate(horizon=np.arange(22), observers=[observer])

# %%
# The cycle of the cyclins
# ------------------------
# The raster should show the same seven-step pattern three times after the first two steps: E2F turns on CycE, CycA
# follows, CycB and Cdc20 turn on, and Cdh1 returns as CycB is degraded. Without CycD, the second panel, the quiescent
# state stays fixed.

cycling = trajectory
resting = MammalianCellCycleSystem(active=('Rb', 'p27', 'Cdh1')).prepare().simulate(horizon=np.arange(22))
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, trajectory, title in zip(
    axes,
    (cycling, resting),
    ('CycD on: a cycle of period 7', 'CycD off: quiescence'),
    strict=False,
):
    raster = [trajectory.get_values(f'{name}.x') for name in PROTEINS]
    ax.imshow(raster, aspect='auto', cmap='Greys', interpolation='nearest')
    ax.set_yticks(range(len(PROTEINS)), PROTEINS)
    ax.set_xlabel('step')
    ax.set_title(title)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the cycle rests or runs with the growth signal while a
# knockout stays off.

CELL_CYCLE = ('CycD', 'Rb', 'E2F', 'CycE', 'CycA', 'p27', 'Cdc20', 'Cdh1', 'Ubc', 'CycB')


def _states(trajectory, names):
    """Return the Boolean states of a network as strings of bits, one per step."""
    values = np.array([trajectory.get_values(f'{name}.x') for name in names]).T.astype(int)
    return [''.join(str(bit) for bit in row) for row in values]


def _period(states):
    """Return the period of the cycle that a sequence of states ends on."""
    last = states[-1]
    return next(lag for lag in range(1, len(states)) if states[-1 - lag] == last)


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _seeded(system, random_state):
    """Return a system with a seed, keeping a seed it holds."""
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a seeded system, with its tuned solver unless one is given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, 0).prepare().simulate(_horizon(until, dt))


check_system(MammalianCellCycleSystem())

# The quiescent state is fixed without CycD and that CycD drives a cycle of period 7.
quiescent = _run_with_solver(MammalianCellCycleSystem(active=('Rb', 'p27', 'Cdh1')), until=5, dt=1)
assert set(_states(quiescent, CELL_CYCLE)) == {'0100010100'}
cycling = _run_with_solver(MammalianCellCycleSystem(), until=30, dt=1)
assert _period(_states(cycling, CELL_CYCLE)) == 7
assert cycling.get_values('CycB.x')[10:].max() == 1

# A knocked-out cyclin stays off and that the cycle stops without CycE and CycA.
trajectory = _run_with_solver(MammalianCellCycleSystem(knockouts=('CycE', 'CycA')), until=30, dt=1)
assert trajectory.get_values('CycA.x').max() == 0
assert _period(_states(trajectory, CELL_CYCLE)) == 1
