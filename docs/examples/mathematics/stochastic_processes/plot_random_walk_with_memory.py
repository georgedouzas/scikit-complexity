"""
# Random walk with memory

Three hundred walkers move by a velocity that keeps half of its last value and gains a normal kick at every step, so
their paths are smoother than those of a simple random walk and spread out faster.
"""

# %%
# The walkers start at rest at 0 with the memory `alpha = 0.5` and kicks of deviation 1, and walk for 200 steps. The
# blueprint shows the positions of all walkers over the whole run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import draw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class MemoryWalkerElement(Element):
    """Walkers on the real line, each with its position `x` and its velocity `v`.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        v:
            The initial velocity, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The line the walkers live on, whose axis `x` makes `x` their position, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        v: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.v = v


class MemoryStepInteraction(Interaction):
    """Step of a walk whose velocity is an autoregressive process, `x <- x + v` and `v <- alpha v + xi`.

    The noise `xi` is normal with mean 0 and deviation `sigma`, drawn anew at every step for every walker.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose positions `x` and velocities `v` the step sets.

        alpha:
            The memory of the velocity.

        sigma:
            The deviation of the noise of the velocity.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers', alpha: float = 0.5, sigma: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next position and the next velocity as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, v = context.target.x, context.target.v
        self.laws_: list[BaseLaw] = [
            UpdateLaw(x, x + v),
            UpdateLaw(v, context.alpha * v + draw('xi', 'norm', loc=0, scale=context.sigma)),
        ]


class RandomWalkWithMemorySystem(BaseSystem):
    """Random walks whose velocity is an autoregressive process.

    The walks follow `x ← x + v` and `v ← alpha v + xi`.

    The noise `xi` is normal with mean 0 and deviation `sigma`, and the walks start from `x = v = 0`. The pair `(x, v)`
    is Markovian while the displacements are correlated, so the mean squared displacement grows as `sigma² t / (1 -
    alpha)²` at long times instead of `sigma² t / (1 - alpha²)` for uncorrelated steps of the same variance. The system
    has the positions `walkers.x` and the velocities `walkers.v`.

    Args:
        n_walkers:
            The number of independent walkers.

        alpha:
            The memory `alpha` of the velocity, between 0 and 1.

        sigma:
            The deviation `sigma` of the noise.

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
        - Bertin 2021
    """

    _topics = ('random walk', 'discrete map', 'memory', 'autoregressive')

    def __init__(
        self,
        *,
        n_walkers: int = 2000,
        alpha: float = 0.5,
        sigma: float = 1.0,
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
        self.alpha = alpha
        self.sigma = sigma

    def _build_system(self) -> System:
        """Return the system of the walkers on a line and their steps."""
        walkers = MemoryWalkerElement('walkers', n_members=self.n_walkers, space=ContinuousSpace(n_dim=1))
        step = MemoryStepInteraction('step', target='walkers', alpha=self.alpha, sigma=self.sigma)
        return System(self.label, elements=[walkers], interactions=[step])


SYSTEM = 'random_walk_with_memory'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/walkers/x',
        name='positions x',
        axis_x=rrb.TimeAxis(view_range=whole_run),
        plot_legend=rrb.PlotLegend(visible=False),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    RandomWalkWithMemorySystem(n_walkers=300, alpha=0.5, sigma=1.0, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# Mean squared displacement
# -------------------------
# The second moments of `(x, v)` follow a linear recursion, which gives the exact mean squared displacement. It should
# match the simulation and grow at long times with the slope `sigma^2 / (1 - alpha)^2 = 4`, larger than the slope
# `sigma^2 / (1 - alpha^2)` that steps of the same variance would give without correlation.

times = np.asarray(trajectory.times)
moments, exact = np.zeros(3), []
for _ in times:
    exact.append(moments[0])
    xx, xv, vv = moments
    moments = np.array([xx + 2 * xv + vv, 0.5 * (xv + vv), 0.25 * vv + 1.0])
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(times, np.mean(trajectory.get_values('walkers.x') ** 2, axis=1), label='simulation')
ax.plot(times, exact, '--', color='black', label='exact second moment')
ax.plot(times, times / (1 - 0.5**2), ':', color='grey', label='uncorrelated steps')
ax.set_xlabel('step t')
ax.set_ylabel('mean squared displacement')
ax.set_title('Correlated velocities speed up diffusion')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the walk with memory has its exact second moments.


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


def _memory_msd(t, alpha, sigma):
    """Return the exact mean squared displacement of the random walk with memory after `t` steps from rest."""
    xx = xv = vv = 0.0
    for _ in range(t):
        xx, xv, vv = xx + 2 * xv + vv, alpha * (xv + vv), alpha**2 * vv + sigma**2
    return xx


check_system(RandomWalkWithMemorySystem(n_walkers=300, alpha=0.5, sigma=1.0, random_state=0))

# Check that the mean squared displacement matches the exact second moments of the walk.
positions = _final(RandomWalkWithMemorySystem(n_walkers=4000), 500).get_values('walkers.x')[-1]
np.testing.assert_allclose(np.mean(positions**2), _memory_msd(500, 0.5, 1.0), rtol=0.1, atol=0.0)
