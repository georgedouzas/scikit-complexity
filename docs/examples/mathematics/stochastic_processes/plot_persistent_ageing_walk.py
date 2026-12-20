"""
# Persistent ageing walk

Each walker draws a direction, up or down, and keeps it for longer the older the walk is: a direction drawn at step
`t` is held for `ceil(t^beta)` steps. This is the ageing walk of Thurner et al. Its decisions become rarer, so its
number of possible paths grows more slowly than `2^t`, and it belongs to the entropy class `(1, 1 / (1 - beta))`.
"""

# %%
# Six walkers start at 0 with `beta = 0.5` and take 299 steps. The system logs only the number of walkers, so after the
# run the positions of the six walkers are logged as time series, and the blueprint puts them first, as the primary
# view. Their straight runs grow longer with time.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, ZZ

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class PersistentAgeingWalkerView(AgentViewProtocol, Protocol):
    """View of a persistent ageing walker, with its values as attributes."""

    x: float
    d: float
    hold: float
    steps: float
    decisions: float


class PersistentAgeingWalkerElement(Element):
    """Walkers on the integers that keep a direction for longer and longer.

    Each walker has its position `x`, its direction `d`, the steps `hold` left before its next decision, the steps
    `steps` it has taken, and the decisions `decisions` it has made.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        d:
            The initial direction, 1 or -1, one per walker or shared.

        hold:
            The initial number of steps left before the next decision, one per walker or shared.

        steps:
            The initial number of steps taken, one per walker or shared.

        decisions:
            The initial number of decisions, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'x'})

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, ZZ] = 0.0,
        d: Annotated[object, ZZ] = 1.0,
        hold: Annotated[object, NN] = 0.0,
        steps: Annotated[object, NN] = 0.0,
        decisions: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.d = d
        self.hold = hold
        self.steps = steps
        self.decisions = decisions


class PersistentAgeingStepInteraction(Interaction):
    """Step of the ageing walk of Thurner et al., which keeps a direction drawn at step `t` for `ceil(t^beta)` steps.

    At step `t`, counted from 1, a walker with no steps left draws the direction `d = ±1` with equal probability,
    counts one decision, and holds the direction for `ceil(t^beta)` steps. Every walker then moves by `d`.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose positions, directions, holds, steps, and decisions the rule sets.

        beta:
            The exponent of the growth of the time a direction is held, from 0 for a simple random walk to below 1.

    References:
        - Thurner et al. 2018
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers', beta: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the step of every walker as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._step)]

    def _step(self, agent: PersistentAgeingWalkerView, system: SystemView) -> None:
        """Move one walker by its direction, drawing a new one when it holds no more steps."""
        step = agent.steps + 1
        if agent.hold <= 0:
            agent.d = float(system.random_state.choice([-1.0, 1.0]))
            agent.decisions += 1
            agent.hold = float(math.ceil(step**self.beta))
        agent.x += agent.d
        agent.hold -= 1
        agent.steps = step


class PersistentAgeingWalkSystem(BaseSystem):
    """Ageing random walks of Thurner et al., which keep a direction for longer the older they are.

    At step `t` a walker with no steps left draws a direction `±1` and keeps it for `ceil(t^beta)` steps. All walkers
    share their decision times, so after `t` steps each has made `k(t) ~ t^(1 - beta) / (1 - beta)` decisions, has
    `W(t) = 2^k(t)` possible paths, and belongs to the entropy class `(1, 1 / (1 - beta))`. With `beta = 0` the walk is
    a simple random walk. The system has the group `walkers` with the positions `x`, the directions `d`, the steps
    `hold` left before the next decision, the steps `steps` taken, and the decisions `decisions`.

    Args:
        n_walkers:
            The number of independent walkers, all started at 0.

        beta:
            The exponent of the growth of the time a direction is held, from 0 to below 1.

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
        - Thurner et al. 2018
    """

    _topics = ('random walk', 'agents', 'history dependence', 'ageing', 'generalised entropy')

    def __init__(
        self,
        *,
        n_walkers: int = 50,
        beta: float = 0.5,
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
        self.n_walkers = n_walkers
        self.beta = beta

    def _build_system(self) -> System:
        """Return the system of the walkers and the rule of their persistent ageing steps."""
        step = PersistentAgeingStepInteraction('step', target='walkers', beta=self.beta)
        walkers = PersistentAgeingWalkerElement('walkers', n_members=self.n_walkers)
        return System(self.label, elements=[walkers], interactions=[step])


SYSTEM = 'persistent_ageing_walk'


def states(trajectory, name):
    """Return a state of the walkers, one row per step."""
    return np.array([trajectory.get_agents('walkers', frame).values[name] for frame in range(len(trajectory.times))])


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/positions', name='positions', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    PersistentAgeingWalkSystem(n_walkers=6, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(300.0), observers=[observer])
)
positions = states(trajectory, 'x')
for walker in range(6):
    observer.recording_.send_columns(
        f'positions/walker_{walker}',
        indexes=[rr.TimeColumn('sim_time', duration=trajectory.times)],
        columns=rr.Scalars.columns(scalars=positions[:, walker]),
    )
observer.recording_.flush()

# %%
# Fewer and fewer decisions
# -------------------------
# All walkers share their decision times, so one walker is enough to count them. After `t` steps a walker has made
# `k(t) ~ t^(1 - beta) / (1 - beta)` decisions, the dashed lines, and has `2^k(t)` possible paths. For `beta = 0` it
# decides at every step, a simple random walk.

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for beta in (0.0, 0.3, 0.5, 0.7):
    walk = PersistentAgeingWalkSystem(n_walkers=1, beta=beta, random_state=1)
    run = walk.prepare().simulate(horizon=np.arange(2001.0))
    decisions = states(run, 'decisions')[:, 0]
    (line,) = ax.loglog(run.times[1:], decisions[1:], label=f'beta = {beta}')
    ax.loglog(run.times[1:], run.times[1:] ** (1 - beta) / (1 - beta), '--', color=line.get_color(), linewidth=0.8)
ax.set_xlabel('step t')
ax.set_ylabel('decisions k(t)')
ax.set_title('Decisions grow as t^(1 - beta) / (1 - beta) (dashed)')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and ageing walkers share their decision times and spread
# diffusively without ageing.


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


def _final(system, until):
    """Return the trajectory of a system run to `until` with frames at the start and the end only."""
    return _run(system, until, dt=until)


check_system(PersistentAgeingWalkSystem(n_walkers=6, random_state=0))

# Check that walkers with `beta = 0.5` share about 200 decisions, `t^(1 - beta) / (1 - beta)`, in 10,000 steps.
walkers = _final(PersistentAgeingWalkSystem(n_walkers=5, beta=0.5), 10_000).get_agents('walkers', 1).values
assert np.unique(walkers['decisions']).size == 1
np.testing.assert_allclose(walkers['decisions'][0], 200, rtol=0.0, atol=2)

# Check that walkers with `beta = 0` have a mean squared displacement of `t`.
positions = _final(PersistentAgeingWalkSystem(n_walkers=4000, beta=0.0), 100).get_agents('walkers', 1).values['x']
np.testing.assert_allclose(np.mean(positions**2), 100, rtol=0.05, atol=0.0)
