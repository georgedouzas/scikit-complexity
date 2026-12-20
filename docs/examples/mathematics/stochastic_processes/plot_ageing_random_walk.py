"""
# Ageing random walk

Each walker steps up with a probability that falls with the number of up steps it has already taken, so the walk
remembers its history: after a few early up steps the walkers drift downward almost like straight lines, their rare
up steps growing only as a power of time below 1. This decaying up probability is not the ageing walk of Thurner et
al., which keeps a direction for longer and longer and is shown in the persistent ageing walk example.
"""

# %%
# Six walkers start at 0 with `p = 0.5` and `nu = 1` and take 299 steps. The system logs only the number of walkers, so
# after the run the positions of the six walkers are logged as time series, and the blueprint puts them first, as the
# primary view.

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


class AgeingWalkerView(AgentViewProtocol, Protocol):
    """View of an ageing walker, with its values as attributes."""

    x: float
    ups: float


class AgeingWalkerElement(Element):
    """Walkers on the integers, each with its position `x` and its number `ups` of up steps.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        ups:
            The initial number of up steps, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'x'})

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, ZZ] = 0.0,
        ups: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.ups = ups


class AgeingStepInteraction(Interaction):
    """Step of an ageing walker, up with the probability `p / (1 + k)^nu` after `k` up steps and down otherwise.

    Every walker runs the rule once per step. The rule decays the up probability, and is not the ageing walk of Thurner
    et al. (2018), which `PersistentAgeingStepInteraction` steps.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose positions `x` and numbers `ups` of up steps the rule sets.

        p:
            The probability of the first up step.

        nu:
            The exponent of the decay of the up probability with the number of up steps.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers', p: float = 0.5, nu: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.p = p
        self.nu = nu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the step of every walker as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._step)]

    def _step(self, agent: AgeingWalkerView, system: SystemView) -> None:
        """Step one walker up or down, counting its up steps."""
        up = float(system.random_state.random() < self.p / (1 + agent.ups) ** self.nu)
        agent.ups += up
        agent.x += 2 * up - 1


class AgeingRandomWalkSystem(BaseSystem):
    """Ageing random walks.

    The up steps become rarer the more of them a walker has taken.

    After `k` up steps a walker steps up with probability `p / (1 + k)^nu`, so the walk is history dependent and, for
    `nu > 0`, its number of up steps grows as `n^(1 / (1 + nu))` after `n` steps. This decaying up probability is not
    the ageing walk of Thurner et al. (2018, section 6.4.3.1), which keeps a direction for `ceil(t^beta)` steps and is
    `PersistentAgeingWalkSystem`. The system has the group `walkers`.

    Args:
        n_walkers:
            The number of independent walkers, all started at 0.

        p:
            The probability of the first up step.

        nu:
            The exponent of the decay of the up probability.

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
    """

    _topics = ('random walk', 'agents', 'history dependence', 'ageing')

    def __init__(
        self,
        *,
        n_walkers: int = 50,
        p: float = 0.5,
        nu: float = 1.0,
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
        self.p = p
        self.nu = nu

    def _build_system(self) -> System:
        """Return the system of the walkers and the rule of their steps."""
        step = AgeingStepInteraction('step', target='walkers', p=self.p, nu=self.nu)
        walkers = AgeingWalkerElement('walkers', n_members=self.n_walkers)
        return System(self.label, elements=[walkers], interactions=[step])


SYSTEM = 'ageing_random_walk'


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
    AgeingRandomWalkSystem(n_walkers=6, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(300.0))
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
# Sublinear growth of the up steps
# --------------------------------
# After `k` up steps the next step goes up with probability `p / (1 + k)^nu`, so the mean number of up steps after `n`
# steps should grow as `n^(1 / (1 + nu))`: as `√n` for `nu = 1`, as `n^(2/3)` for `nu = 0.5`, and as `n^(1/3)` for
# `nu = 2`, approached as straight lines of those slopes on log-log axes at long times, over 500 walkers and 1000 steps.

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for nu in (0.5, 1.0, 2.0):
    run = AgeingRandomWalkSystem(n_walkers=500, nu=nu, random_state=1).prepare().simulate(horizon=1000)
    ups = states(run, 'ups').mean(axis=1)
    (line,) = ax.loglog(run.times[1:], ups[1:], label=f'nu = {nu}')
    ax.loglog(
        run.times[10:],
        ups[-1] * (run.times[10:] / run.times[-1]) ** (1 / (1 + nu)),
        '--',
        color=line.get_color(),
    )
ax.set_xlabel('step n')
ax.set_ylabel('mean number of up steps')
ax.set_title('Up steps grow as n^(1 / (1 + nu)) (dashed)')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and ageing walkers take up steps that grow as the square
# root of time.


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


check_system(AgeingRandomWalkSystem(n_walkers=6, random_state=0))

# Check that up steps grow linearly without ageing and as the square root of the steps for `nu = 1`.
ups = _run(AgeingRandomWalkSystem(n_walkers=200, nu=0.0), 100).get_agents('walkers', 100).values['ups']
np.testing.assert_allclose(ups.mean(), 50, rtol=0.05, atol=0.0)
ups = _run(AgeingRandomWalkSystem(n_walkers=200, nu=1.0), 100).get_agents('walkers', 100).values['ups']
np.testing.assert_allclose(ups.mean(), math.sqrt(100) - 1, rtol=0.2, atol=0.0)

# Check that 1000 walkers with `p = 0.5` and `nu = 1` take about `sqrt(1000)` up steps in 1000 steps.
ups = _final(AgeingRandomWalkSystem(n_walkers=1000, p=0.5, nu=1.0), 1000).get_agents('walkers', 1).values['ups']
np.testing.assert_allclose(ups.mean(), math.sqrt(1000), rtol=0.05, atol=0.0)
