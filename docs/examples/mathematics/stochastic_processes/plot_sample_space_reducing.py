"""
# Sample-space-reducing process

A ball on a staircase of ten states can only jump down, to a random lower state, and restarts at the top once it
reaches the bottom: its path is a series of descending staircases. Because high states are skipped more often than
low ones, the visits follow Zipf's law, the frequency of state `i` falling as `1 / i`.
"""

# %%
# Twenty balls jump for 40 steps with `lam = 1`, so every jump goes down. The system logs only the number of balls, so
# after the run the level of one ball is logged as a time series, and the blueprint puts it first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system, expect_error
from shared.mathematics.reducing import BallElement, BallView
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

RESTARTS = ('top', 'random')


class ReducingJumpInteraction(Interaction):
    """Jump of a ball of the sample-space-reducing process to a lower state, to any state, or to its restart.

    A ball at state 1 restarts from the top state `n_states` with `restart='top'`, or from a state drawn uniformly from
    all states with `restart='random'`, as Thurner et al. (2018) pose it. Otherwise it jumps with probability `lam`
    uniformly to a state below its own, and else uniformly to any state, so the states are visited with probabilities
    proportional to `i^(-lam)`. With `restart='top'` the top state is visited as often as state 1, since every ball at
    state 1 goes there next.

    Args:
        label:
            The label of the interaction.

        target:
            The balls that jump.

        n_states:
            The number of states.

        lam:
            The probability of a reducing jump.

        restart:
            Where a ball at state 1 goes next, `'top'` for the top state or `'random'` for a uniformly random state.

    References:
        - Thurner et al. 2018
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'balls',
        n_states: int = 10,
        lam: float = 1.0,
        restart: str = 'top',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.n_states = n_states
        self.lam = lam
        self.restart = restart

    def _check(self) -> None:
        """Raise an error for an unknown restart.

        Raises:
            ValidationError:
                The restart is neither `'top'` nor `'random'`.
        """
        super()._check()
        self._check_variant('restart', self.restart, RESTARTS)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the jump of every ball as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._jump)]

    def _jump(self, agent: BallView, system: SystemView) -> None:
        """Move a ball to its next state."""
        top = round(self.n_states)
        if agent.level <= 1 and self.restart == 'top':
            agent.level = float(top)
        elif agent.level <= 1:
            agent.level = float(system.random_state.integers(1, top + 1))
        elif system.random_state.random() < self.lam:
            agent.level = float(system.random_state.integers(1, round(agent.level)))
        else:
            agent.level = float(system.random_state.integers(1, top + 1))


class SampleSpaceReducingSystem(BaseSystem):
    """Sample-space-reducing processes.

    Their state visits follow Zipf's law `1 / i` for `lam = 1`.

    A ball at state 1 restarts at the top state with `restart='top'`, so the top state is visited as often as state 1
    and Zipf's law holds only below the top. With `restart='random'` it restarts at a uniformly random state, as Thurner
    et al. (2018) pose the process, and Zipf's law holds at every state. The system has the group `balls` of state
    `level`.

    Args:
        n_balls:
            The number of independent balls, all started at the top state.

        n_states:
            The number of states.

        lam:
            The probability of a reducing jump, the exponent of the visiting distribution.

        restart:
            Where a ball at state 1 goes next, `'top'` for the top state or `'random'` for a uniformly random state.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
        - Corominas-Murtra, Hanel, and Thurner 2015
        - Thurner et al. 2018
    """

    _topics = ('sample space reduction', 'agents', 'zipf', 'power law')

    def __init__(
        self,
        *,
        n_balls: int = 20,
        n_states: int = 10,
        lam: float = 1.0,
        restart: str = 'top',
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
        self.n_balls = n_balls
        self.n_states = n_states
        self.lam = lam
        self.restart = restart

    def _build_system(self) -> System:
        """Return the system of the balls at the top state and their jumps."""
        jump = ReducingJumpInteraction(
            'jump',
            target='balls',
            n_states=self.n_states,
            lam=self.lam,
            restart=self.restart,
        )
        return System(
            self.label,
            elements=[BallElement('balls', level=float(self.n_states), n_members=self.n_balls)],
            interactions=[jump],
        )


SYSTEM = 'sample_space_reducing'


def levels(trajectory):
    """Return the levels of the balls, one row per step."""
    return np.array([trajectory.get_agents('balls', frame).values['level'] for frame in range(len(trajectory.times))])


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/levels', name='level of one ball', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = SampleSpaceReducingSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(41.0))
path = levels(trajectory)
observer.recording_.send_columns(
    'levels/ball_0',
    indexes=[rr.TimeColumn('sim_time', duration=trajectory.times)],
    columns=rr.Scalars.columns(scalars=path[:, 0]),
)
observer.recording_.flush()

# %%
# Zipf's law and its noisy versions
# ---------------------------------
# Over 200 balls and 1000 steps on 100 states, the share of visits to state `i`, below the restart state 100, should
# fall as `i^(-lam)`: as Zipf's `1 / i` for strictly reducing jumps, `lam = 1`, more flatly when a share `1 - lam` of
# the jumps may go anywhere, and uniformly for `lam = 0`.

fig, ax = plt.subplots(figsize=(6.5, 4.5))
states = np.arange(1, 100)
for lam in (1.0, 0.7, 0.4, 0.0):
    run = SampleSpaceReducingSystem(n_balls=200, n_states=100, lam=lam, random_state=1).prepare().simulate(horizon=1000)
    visits = np.bincount(levels(run)[100:].astype(int).ravel(), minlength=101)[1:100]
    (line,) = ax.loglog(states, visits / visits.sum(), '.', label=f'lam = {lam}')
    reference = states ** (-lam)
    ax.loglog(states, reference / reference.sum(), color=line.get_color(), linewidth=0.8)
ax.set_xlabel('state i')
ax.set_ylabel('share of visits')
ax.set_title('Visits fall as i^-lam (lines)')
ax.legend()
plt.show()

# %%
# The restart at the top or at random
# -----------------------------------
# A ball at state 1 restarts at the top state by default, so the top is visited as often as state 1 and Zipf's law
# holds only below it. Thurner et al. restart the ball at a uniformly random state instead, `restart='random'`, and
# then the visits follow `1 / i` at every state, the top included. Over 200 balls and 2000 steps on 10 states, the
# visits times `i` over the visits of state 1 should be 1 at every state for the random restart, and 10 at the top for
# the restart at the top.

fig, ax = plt.subplots(figsize=(6.5, 4.5))
states = np.arange(1, 11)
for restart in ('top', 'random'):
    run = (
        SampleSpaceReducingSystem(n_balls=200, n_states=10, restart=restart, random_state=2)
        .prepare()
        .simulate(horizon=np.arange(2001.0))
    )
    visits = np.bincount(levels(run)[1:].astype(int).ravel(), minlength=11)[1:]
    ax.plot(states, visits * states / visits[0], 'o-', label=f"restart = '{restart}'")
ax.axhline(1, color='gray', linewidth=0.8, label='Zipf, 1 / i')
ax.set_yscale('log')
ax.set_xlabel('state i')
ax.set_ylabel('visits times i over the visits of state 1')
ax.set_title('The random restart keeps Zipf at the top')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and sample-space-reducing processes visit their states by
# Zipf's law for every restart.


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


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


def _get_scaled_visits(restart: str) -> np.ndarray:
    """Return the visits of every state times the state, over the visits of state 1, of 200 balls on 10 states."""
    trajectory = _run(SampleSpaceReducingSystem(n_balls=200, n_states=10, restart=restart), 2000)
    visits = np.concatenate([trajectory.get_agents('balls', frame).values['level'] for frame in range(1, 2001)])
    counts = np.bincount(visits.astype(int), minlength=11)[1:]
    return counts * np.arange(1, 11) / counts[0]


check_system(SampleSpaceReducingSystem(random_state=0))

# Check that a sample-space-reducing process visits state `i` with a frequency proportional to `1 / i`.
trajectory = _run(SampleSpaceReducingSystem(n_balls=200, n_states=10), 200)
visits = np.concatenate([trajectory.get_agents('balls', frame).values['level'] for frame in range(1, 201)])
counts = np.bincount(visits.astype(int), minlength=11)
np.testing.assert_allclose(counts[1] / counts[2], 2, rtol=0.1, atol=0.0)
np.testing.assert_allclose(counts[1] / counts[5], 5, rtol=0.15, atol=0.0)

# Check that the default restart gives Zipf's law below the top and visits the top as often as state 1.
scaled = _get_scaled_visits('top')
np.testing.assert_allclose(scaled[:-1], np.ones(9), rtol=0.0, atol=0.1)
np.testing.assert_allclose(scaled[-1] / 10, 1, rtol=0.05, atol=0.0)

# Check that the random restart gives Zipf's law at every state, the top included.
scaled = _get_scaled_visits('random')
np.testing.assert_allclose(scaled, np.ones(10), rtol=0.0, atol=0.1)

# Check that an unknown restart raises an error naming the restarts.
with expect_error(ValidationError, 'restart'):
    SampleSpaceReducingSystem(restart='bottom').prepare()
