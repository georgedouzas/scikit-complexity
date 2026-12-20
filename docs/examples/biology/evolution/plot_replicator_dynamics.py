"""
# Replicator dynamics

In the hawk-dove game a hawk does well among doves and badly among hawks, so neither strategy can take over: whatever
the start, the share of hawks settles at `V / C`, the mixed equilibrium of the game.
"""

# %%
# The example builds `ReplicatorDynamicsSystem` with the value `V = 2` and the cost `C = 3` of a fight, and starts it
# with 5% hawks. The observer saves every second frame with the default blueprint, whose primary view is the time series
# of the shares of hawks and doves.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.populations import ReplicatorInteraction
from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws.utils import reduction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class StrategyElement(Element):
    """Strategy of an evolutionary game, with the share `x` of players.

    The share is the one of the population that plays the strategy.

    Args:
        label:
            The label of the strategy or of the group of strategies.

        x:
            The initial share, one per strategy or shared.

        n_members:
            The number of strategies, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class ReplicatorDynamicsSystem(BaseSystem):
    """The replicator dynamics of a game, by default hawks and doves.

    Hawks and doves settle at a share `V / C` of hawks.

    Every strategy is a member of the group `population`, and it grows with its payoff above the mean payoff. The hawks
    and doves game has the payoff matrix `((V - C) / 2, V), (0, V / 2)` with hawks first. When the cost of a fight `C`
    exceeds the value `V`, hawks and doves coexist with `V / C` hawks, and otherwise hawks take over. A payoff matrix
    gives any other game, such as the prisoner's dilemma or rock, paper, scissors. The system has the shares
    `population.x` of the strategies, hawks first.

    Args:
        x:
            The initial shares of the strategies, or `None` for equal shares.

        payoff:
            The payoff matrix of another game, one row per strategy, or `None` for hawks and doves.

        V:
            The value of the resource contested by hawks and doves.

        C:
            The cost of a fight between hawks.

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

    References:
        - Taylor and Jonker 1978
        - Maynard Smith 1982
        - Gros 2015
        - Szabó and Fáth 2007
    """

    _topics = ('evolutionary game', 'replicator', 'ode', 'game theory')

    def __init__(
        self,
        *,
        x: Sequence[float] | None = None,
        payoff: Sequence[Sequence[float]] | None = None,
        V: float = 2.0,
        C: float = 3.0,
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
        self.x = x
        self.payoff = payoff
        self.V = V
        self.C = C

    def _build_system(self) -> System:
        """Return the system of replicator dynamics of a game."""
        matrix = (
            (((self.V - self.C) / 2, self.V), (0.0, self.V / 2))
            if self.payoff is None
            else tuple(tuple(row) for row in self.payoff)
        )
        strategies = len(matrix)
        shares = [1 / strategies] * strategies if self.x is None else list(self.x)
        population = StrategyElement('population', x=shares, n_members=strategies)
        weights = np.asarray(matrix, dtype=float)
        replication = ReplicatorInteraction(
            'replication',
            target='population',
            fitness=lambda s: reduction(s.target.x, weights=weights),
        )
        return System(self.label, elements=[population], interactions=[replication])


SYSTEM = 'replicator_dynamics'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    ReplicatorDynamicsSystem(x=[0.05, 0.95], V=2.0, C=3.0)
    .prepare()
    .simulate(horizon=np.arange(301) * 0.1, observers=[observer])
)

# %%
# The mixed equilibrium
# ---------------------
# The hawks grow when their payoff `(V - C) / 2 x + V (1 - x)` exceeds that of the doves `V / 2 (1 - x)`, that is
# while their share `x` is below `V / C`. Started from few or many hawks, the share should converge to `2 / 3`.

fig, ax = plt.subplots(figsize=(7, 4))
for start in [0.05, 0.3, 0.6, 0.95]:
    trajectory = ReplicatorDynamicsSystem(x=[start, 1 - start]).prepare().simulate(horizon=np.arange(301) * 0.1)
    ax.plot(trajectory.times, trajectory.get_values('population.x')[:, 0], label=f'{start:.0%} hawks at the start')
ax.axhline(2 / 3, color='black', linestyle='--', label='V / C')
ax.set_xlabel('time')
ax.set_ylabel('share of hawks')
ax.set_title('Every start converges to V / C hawks')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must; hawks settle at the share `V / C`, and rock, paper, and scissors
# keep the simplex and the product of shares.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with a solver and a seed it does not hold, if given."""
    if solver is not None:
        system.set_params(solver=solver)
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


PRECISE = ScipyODESolver(method='DOP853', rtol=1e-12, atol=1e-14)


check_system(ReplicatorDynamicsSystem(x=[0.05, 0.95], V=2.0, C=3.0))
assert '\nReferences:\n' in str(ReplicatorDynamicsSystem.__doc__)
shares = _run_until(ReplicatorDynamicsSystem(V=2.0, C=3.0), 50, dt=1.0, solver=PRECISE).get_values('population.x')
assert abs(shares[-1][0] - 2 / 3) <= 1e-4
assert abs(shares[-1].sum() - 1) <= 1e-6

game = ((0, -1, 1), (1, 0, -1), (-1, 1, 0))
system = ReplicatorDynamicsSystem(x=[0.5, 0.3, 0.2], payoff=game).prepare().system_
assert system.elements[0].n_members == 3
shares = _run_until(system, 100, dt=0.5, solver=PRECISE).get_values('population.x')
assert np.abs(shares.sum(axis=1) - 1).max() < 1e-10
assert np.abs(np.prod(shares, axis=1) - 0.03).max() < 1e-6
