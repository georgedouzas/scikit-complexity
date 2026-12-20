"""
# Cascading sample-space-reducing process

A ball on a staircase of states jumps down to a random lower state and, wherever it lands, multiplies into `mu` balls,
each of which keeps falling. The cascade ends when every ball reaches the bottom, and the visits of the states follow
the power law `i^(-mu)`, whatever the multiplication factor, not only the Zipf exponent 1.
"""

# %%
# A hundred cascades with `mu = 1.5` fall from the top of 100 states. The system logs the number of balls, which grows
# as the cascades branch and falls to 0 as they reach the bottom, and the blueprint shows it.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.mathematics.reducing import BallElement, BallView
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class CascadeInteraction(Interaction):
    """Cascade of balls that multiply by `mu` as they jump to lower states.

    At every step a ball at state 1 leaves the cascade, and any other ball becomes `floor(mu)` balls, and one more with
    the probability of the rest, each at a state drawn uniformly below its own.

    Args:
        label:
            The label of the interaction.

        target:
            The balls of the cascade.

        mu:
            The mean number of balls a ball becomes at every jump, the multiplication factor.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'balls', mu: float = 1.5) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the jump of every ball as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._jump)]

    def _jump(self, agent: BallView, system: SystemView) -> None:
        """Replace a ball by its offspring at lower states, or remove it at state 1."""
        if agent.level > 1:
            whole = math.floor(self.mu)
            for _ in range(whole + int(system.random_state.random() < self.mu - whole)):
                agent.create(level=float(system.random_state.integers(1, round(agent.level))))
        agent.remove()


class CascadingSampleSpaceReducingSystem(BaseSystem):
    """Cascading sample-space-reducing processes.

    Their visits follow the power law `i^(-mu)` for any `mu`.

    Every cascade starts with one ball at the top state `n_states`. At every step each ball above state 1 jumps to a
    state drawn uniformly below its own and becomes `mu` balls there, `floor(mu)` and one more with the probability of
    the rest, and a ball at state 1 leaves the cascade. Every ball stays one step, so the states of the balls of all
    frames are the visits, distributed as `i^(-mu)` (Thurner et al. 2018, section 3.3.5.4). For `mu < 1` balls are lost
    on the way, `1 - mu` being the probability of a removal. With a conservation law that makes the states of the new
    balls sum to the state of their parent, the exponent is 2 whatever `mu`, the case of `FragmentationSystem`. The
    system has the group `balls` of state `level`.

    Args:
        n_cascades:
            The number of independent cascades, run together.

        n_states:
            The number of states.

        mu:
            The multiplication factor, the mean number of balls a ball becomes at every jump.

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
        - Corominas-Murtra, Hanel, and Thurner 2017
        - Thurner et al. 2018
    """

    _topics = ('sample space reduction', 'agents', 'cascade', 'power law')

    def __init__(
        self,
        *,
        n_cascades: int = 100,
        n_states: int = 100,
        mu: float = 1.5,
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
        self.n_cascades = n_cascades
        self.n_states = n_states
        self.mu = mu

    def _build_system(self) -> System:
        """Return the system of one ball at the top state per cascade and their jumps."""
        return System(
            self.label,
            elements=[BallElement('balls', level=float(self.n_states), n_members=self.n_cascades)],
            interactions=[CascadeInteraction('cascade', target='balls', mu=self.mu)],
        )


SYSTEM = 'cascading_sample_space_reducing'


def visits(trajectory, n_states):
    """Return the number of visits of every state from 1 to `n_states`, the levels of the balls of every frame."""
    levels = np.concatenate(
        [trajectory.get_agents('balls', frame).values['level'] for frame in range(len(trajectory.times))],
    )
    return np.bincount(levels.astype(int), minlength=n_states + 1)[1:]


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/balls', name='number of balls', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CascadingSampleSpaceReducingSystem(random_state=0).prepare().simulate(horizon=100, observers=[observer])

# %%
# Any exponent
# ------------
# The visits to state `i`, relative to those of state 1, should fall as `i^(-mu)` well below the top state: more
# flatly than Zipf's law when balls are lost on the way, `mu < 1`, as Zipf's law for `mu = 1`, and more steeply when
# the balls multiply.

fig, ax = plt.subplots(figsize=(6.5, 4.5))
states = np.arange(1, 51)
for mu, n_cascades in ((0.5, 3000), (1.0, 1000), (1.5, 200), (2.0, 50)):
    run = (
        CascadingSampleSpaceReducingSystem(n_cascades=n_cascades, mu=mu, random_state=1).prepare().simulate(horizon=100)
    )
    counts = visits(run, 100)[:50]
    (line,) = ax.loglog(states, counts / counts[0], '.', label=f'mu = {mu}')
    ax.loglog(states, states ** (-mu), color=line.get_color(), linewidth=0.8)
ax.set_xlabel('state i')
ax.set_ylabel('visits relative to state 1')
ax.set_title('Visits fall as i^-mu (lines)')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and cascading processes visit their states as `i^(-mu)`.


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


check_system(CascadingSampleSpaceReducingSystem(random_state=0))

# Check that the visits of cascades that multiply by `mu` fall off as `i^(-mu)`.
for mu, n_cascades in [(0.5, 3000), (1.0, 1000), (2.0, 50)]:
    trajectory = _run(CascadingSampleSpaceReducingSystem(n_cascades=n_cascades, n_states=100, mu=mu), 101)
    visits = np.concatenate([trajectory.get_agents('balls', frame).values['level'] for frame in range(102)])
    counts = np.bincount(visits.astype(int), minlength=101)
    states = np.arange(2, 31)
    slope = np.polyfit(np.log(states), np.log(counts[states]), 1)[0]
    np.testing.assert_allclose(slope, -mu, rtol=0.0, atol=0.15)
    assert trajectory.get_values('balls.count')[-1] == 0
