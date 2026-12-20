"""
# Boltzmann wealth

Every agent starts with one unit of wealth and, each step, gives one unit to a random agent if it has any. Although
the rule treats everyone alike, chance alone concentrates the wealth: the distribution relaxes to an exponential,
Boltzmann-like law, with many agents at zero and a few rich ones, and the Gini coefficient climbs from zero to about
0.6.
"""

# %%
# Three hundred agents trade for 200 steps. The system has no inequality measure of its own, so an observable adds the
# Gini coefficient of the wealth of the traders, which the blueprint shows.

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system, expect_error
from skcomplex.core.analysis import distribution
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.laws.utils import pairs, transfer
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.enums import ScheduleKind
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

UPDATES = (ScheduleKind.RANDOM_SEQUENTIAL.value, ScheduleKind.RANDOM_SITE.value)
PAIR = 2


class TraderView(AgentViewProtocol, Protocol):
    """Trader of the Boltzmann wealth system as its rule sees it, with its `wealth`."""

    wealth: float


class TraderElement(Element):
    """Agent of the Boltzmann wealth system.

    Its wealth in whole units changes only by gifts of one unit.

    Args:
        label:
            The label of the agent or group.

        wealth:
            The initial wealth.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        wealth: Annotated[object, NN] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.wealth = wealth


class BoltzmannWealthSystem(BaseSystem):
    """A Boltzmann wealth exchange system where every agent starts with one unit.

    The `update`, a schedule spelled as in `ScheduleKind`, sets who gives in a step. Under `'random-sequential'`, the
    sweep and the default, every agent with any wealth gives one unit to another agent drawn at random, in a new random
    order. Under `'random-site'`, the pair exchange, a step is `n_agents` exchanges, each between a random ordered pair
    of distinct agents, the first giving one unit to the second when it has any. Both conserve the total wealth. The
    pair exchange reaches the geometric Boltzmann-Gibbs law, under which the share of agents with `w` units is
    `(1/2)^(w+1)` for the mean wealth 1, so half the agents are broke. The sweep lets every agent with wealth give once
    per step, so fewer are broke, about 0.46. The system has the group `traders` and the transfer `gifts`.

    Args:
        n_agents:
            The number of agents.

        update:
            The schedule of the exchanges, `'random-sequential'` for the sweep or `'random-site'` for the pair
            exchange.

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
        - Dragulescu and Yakovenko 2000
    """

    _topics = ('wealth', 'agents', 'exchange')

    def __init__(
        self,
        *,
        n_agents: int = 100,
        update: str = 'random-sequential',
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
        self.n_agents = n_agents
        self.update = update

    def _check(self) -> None:
        """Raise an error for an unknown update.

        Raises:
            ValidationError:
                The update is not one of `UPDATES`.
        """
        super()._check()
        if self.update not in UPDATES:
            names = ', '.join(repr(update) for update in UPDATES)
            error_msg = f'Unknown update {self.update!r} of {type(self).__name__}. Use one of {names}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        give = self._give if self.update == ScheduleKind.RANDOM_SEQUENTIAL else self._give_pairs
        gifts = Interaction('gifts', roles={'target': 'traders'}, laws=lambda s: [UpdateLaw(s, give)])
        return System(
            self.label,
            elements=[TraderElement('traders', n_members=self.n_agents)],
            interactions=[gifts],
        )

    @staticmethod
    def _give(system: SystemViewProtocol) -> None:
        """Let every trader with wealth give one unit to a random trader, in random order."""
        traders = system.get_agents('target')
        found = cast(
            list[tuple[TraderView, TraderView]],
            list(pairs(traders, traders, system.random_state, 'partners')),
        )
        for index in system.random_state.permutation(len(found)):
            giver, receiver = found[int(index)]
            if giver.alive and receiver.alive and giver.wealth > 0:
                transfer(giver, receiver, 1.0, 'wealth')

    @staticmethod
    def _give_pairs(system: SystemViewProtocol) -> None:
        """Let as many random ordered pairs of distinct traders as there are traders exchange one unit in turn."""
        traders = cast(list[TraderView], list(system.get_agents('target')))
        size = len(traders)
        if size < PAIR:
            return
        givers = system.random_state.integers(size, size=size)
        receivers = (givers + system.random_state.integers(1, size, size=size)) % size
        for giver_index, receiver_index in zip(givers, receivers, strict=True):
            giver, receiver = traders[int(giver_index)], traders[int(receiver_index)]
            if giver.alive and receiver.alive and giver.wealth > 0:
                transfer(giver, receiver, 1.0, 'wealth')


SYSTEM = 'boltzmann_wealth'
STEPS = 200


def gini(wealth: np.ndarray) -> float:
    """Return the Gini coefficient of the wealth."""
    return distribution(wealth, kind='gini').gini


system = BoltzmannWealthSystem(n_agents=300)
observables = [Observable('gini', group='traders', variable='wealth', kind=gini)]
whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/gini', name='Gini coefficient', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    system.set_params(observables=observables, random_state=0).prepare().simulate(horizon=STEPS, observers=[observer])
)

# %%
# Stationary distribution of wealth
# ---------------------------------
# Pooling the wealth of all agents over the second half of the run, the probability of holding `w` units should fall
# by a constant factor per unit, a straight line on a logarithmic axis, as for a Boltzmann distribution of energy. The
# Lorenz curve, the share of wealth held by the poorest fraction of agents, should bow far below the line of equality.

wealth = np.concatenate(
    [trajectory.get_agents('traders', frame).values['wealth'] for frame in range(STEPS // 2, STEPS + 1)],
)
counts = np.bincount(wealth.astype(int)) / len(wealth)
units = np.arange(len(counts))
slope, intercept = np.polyfit(units[1:8], np.log(counts[1:8]), 1)
final = np.sort(trajectory.get_agents('traders', STEPS).values['wealth'])
fig, (law, lorenz) = plt.subplots(1, 2, figsize=(10, 4))
law.semilogy(units, counts, 'o', label='simulation')
law.semilogy(units, np.exp(intercept + slope * units), 'k--', lw=0.8, label=f'exp(-w / {-1 / slope:.2f})')
law.set_xlabel('wealth w')
law.set_ylabel('probability P(w)')
law.set_title('An exponential distribution of wealth')
law.legend()
lorenz.plot(np.linspace(0, 1, len(final) + 1), np.r_[0, np.cumsum(final)] / final.sum(), label='Lorenz curve')
lorenz.plot([0, 1], [0, 1], 'k:', label='equality')
lorenz.set_xlabel('share of agents, poorest first')
lorenz.set_ylabel('share of wealth')
lorenz.set_title(f'Final Gini coefficient {gini(final):.2f}')
lorenz.legend()
fig.tight_layout()
plt.show()

# %%
# Sweep and pair exchange
# -----------------------
# The run above is a sweep, the update `'random-sequential'`: every step every agent with wealth gives once, so even
# an agent paid earlier in the step gives once more. Under the pair exchange, the update `'random-site'`, a step is as
# many exchanges as agents, each between a random ordered pair, and the stationary law is the geometric
# Boltzmann-Gibbs law `(1/2)^(w+1)` for the mean wealth 1, with exactly half the agents broke. The sweep leaves fewer
# agents broke.

laws = {}
for update in ('random-sequential', 'random-site'):
    run = BoltzmannWealthSystem(n_agents=300, update=update, random_state=0).prepare().simulate(horizon=STEPS)
    pooled = np.concatenate(
        [run.get_agents('traders', frame).values['wealth'] for frame in range(STEPS // 2, STEPS + 1)],
    ).astype(int)
    laws[update] = np.bincount(pooled, minlength=8)[:8] / len(pooled)
units = np.arange(8)
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(units, laws['random-sequential'], 'o', label=f'sweep, broke {laws["random-sequential"][0]:.3f}')
ax.semilogy(units, laws['random-site'], 's', label=f'pair exchange, broke {laws["random-site"][0]:.3f}')
ax.semilogy(units, 0.5 ** (units + 1), 'k--', lw=0.8, label='geometric (1/2)^(w+1)')
ax.set_xlabel('wealth w')
ax.set_ylabel('probability P(w)')
ax.set_title('The pair exchange reaches the geometric law')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must; both updates keep the total wealth, random exchange approaches the exponential
# law, the default sweep repeats the run recorded before the pair exchange was added, the pair exchange reaches the
# geometric law, and an unknown update is rejected.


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


# The SHA-256 digest of the wealth of 50 traders over 101 frames, recorded before the pair exchange was added.
RECORDED_DIGEST = '58125f655c111d42fd884d236c1f93a3adfc10f0bdac3e3b932bf39299f1c7b0'


def _wealth(trajectory, frames):
    """Return the wealth of the traders at each frame, one row per frame."""
    return np.array([trajectory.get_agents('traders', frame).values['wealth'] for frame in frames])


check_system(BoltzmannWealthSystem(n_agents=300))

for update in ('random-sequential', 'random-site'):
    run = BoltzmannWealthSystem(n_agents=100, update=update, random_state=0).prepare().simulate(horizon=50)
    assert {float(total) for total in _wealth(run, range(51)).sum(axis=1)} == {100.0}

exchange = _run(BoltzmannWealthSystem(n_agents=200), 200)
assert {float(_agents(exchange, 'traders', frame)['wealth'].sum()) for frame in range(201)} == {200.0}
pooled = np.concatenate([_agents(exchange, 'traders', frame)['wealth'] for frame in range(100, 201, 10)])
for k in (1, 2, 3):
    assert math.isclose(np.mean(pooled >= k), 0.5**k, abs_tol=0.06)
assert math.isclose(np.var(pooled), 2.0, rel_tol=0.25)

recorded = _wealth(BoltzmannWealthSystem(n_agents=50, random_state=0).prepare().simulate(horizon=100), range(101))
assert hashlib.sha256(np.ascontiguousarray(recorded, dtype=float).tobytes()).hexdigest() == RECORDED_DIGEST

pairs_run = BoltzmannWealthSystem(n_agents=500, update='random-site', random_state=0).prepare().simulate(horizon=2000)
pooled = _wealth(pairs_run, range(1000, 2001))
assert math.isclose(np.mean(pooled == 0), 0.5, abs_tol=0.02)
assert math.isclose(np.mean(pooled == 1), 0.25, abs_tol=0.02)

with expect_error(ValidationError, r"'random-sequential'.*'random-site'"):
    BoltzmannWealthSystem(update='pair').prepare()
