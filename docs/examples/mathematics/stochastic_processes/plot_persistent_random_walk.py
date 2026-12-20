"""
# Persistent random walk

Three hundred walkers keep the direction of their last step with probability 0.8, so they run in long straight
stretches and fan out faster than walkers that choose every step afresh.
"""

# %%
# The walkers start at 0 with random directions and walk for 200 steps. The blueprint shows the positions of all
# walkers over the whole run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import ZZ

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
from skcomplex.core.types import Observable, Role, check_random_state


class PersistentWalkerElement(Element):
    """Walkers on the integers, each with its direction `d = ±1` and its position `x`.

    Args:
        label:
            The label of the walkers.

        d:
            The initial direction, 1 or -1, one per walker or shared.

        x:
            The initial position, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The line the walkers live on, whose axis `x` makes `x` their position, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        d: Annotated[object, ZZ] = 1.0,
        x: Annotated[object, ZZ] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.d = d
        self.x = x


class PersistentStepInteraction(Interaction):
    """Step of a persistent walk, `x <- x + d`, whose direction `d` reverses with the probability `1 - persistence`.

    The reversal is drawn anew at every step for every walker.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose directions `d` and positions `x` the step sets.

        persistence:
            The probability of keeping the direction at a step.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers', persistence: float = 0.8) -> None:
        super().__init__(label)
        self.target = target
        self.persistence = persistence

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next direction and the next position as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        d, x = context.target.d, context.target.x
        self.laws_: list[BaseLaw] = [
            UpdateLaw(d, d * (1 - 2 * draw('turn', 'bernoulli', p=1 - context.persistence))),
            UpdateLaw(x, x + d),
        ]


class PersistentRandomWalkSystem(BaseSystem):
    """Walkers on the integers that keep the direction of their last step.

    A walker keeps the direction with a probability.

    At every step a walker moves by its direction `d = ±1`, and keeps the direction with probability `q` and reverses it
    otherwise. Successive steps are correlated with `rho = 2 q - 1`, so the walk diffuses faster than a simple random
    walk for `q > 1/2`, with a mean squared displacement that grows as `t (1 + rho) / (1 - rho)` at long times. The
    system has the directions `walkers.d` and the positions `walkers.x`.

    Args:
        n_walkers:
            The number of independent walkers, all started at 0.

        persistence:
            The probability `q` of keeping the direction.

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
        - Jensen 2023
    """

    _topics = ('random walk', 'discrete map', 'persistence', 'diffusion')

    def __init__(
        self,
        *,
        n_walkers: int = 2000,
        persistence: float = 0.8,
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
        self.persistence = persistence

    def _build_system(self) -> System:
        """Return the system of the walkers on a line and their persistent steps."""
        directions = check_random_state(self.random_state).choice([-1.0, 1.0], size=self.n_walkers)
        walkers = PersistentWalkerElement(
            'walkers',
            d=directions,
            n_members=self.n_walkers,
            space=ContinuousSpace(n_dim=1),
        )
        step = PersistentStepInteraction('step', target='walkers', persistence=self.persistence)
        return System(self.label, elements=[walkers], interactions=[step])


SYSTEM = 'persistent_random_walk'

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
    PersistentRandomWalkSystem(n_walkers=300, persistence=0.8, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# Mean squared displacement
# -------------------------
# Successive steps are correlated with `rho = 2 q - 1 = 0.6`, so the mean squared displacement should grow as
# `t (1 + rho) / (1 - rho) - 2 rho (1 - rho^t) / (1 - rho)^2`, four times faster at long times than the `t` of a
# simple random walk, which the dotted line shows.

times = np.asarray(trajectory.times)
rho = 2 * 0.8 - 1
exact = times * (1 + rho) / (1 - rho) - 2 * rho * (1 - rho**times) / (1 - rho) ** 2
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(times, np.mean(trajectory.get_values('walkers.x') ** 2, axis=1), label='simulation')
ax.plot(times, exact, '--', color='black', label='persistent walk')
ax.plot(times, times, ':', color='grey', label='simple random walk')
ax.set_xlabel('step t')
ax.set_ylabel('mean squared displacement')
ax.set_title('Persistence speeds up diffusion fourfold')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and persistent walkers spread with the mean squared
# displacement `(1 + rho) / (1 - rho)` per step.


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


check_system(PersistentRandomWalkSystem(n_walkers=300, persistence=0.8, random_state=0))

# Check that persistent walkers have a mean squared displacement per step of `(1 + rho) / (1 - rho) = 4`.
positions = _final(PersistentRandomWalkSystem(n_walkers=2000, persistence=0.8, random_state=0), 1000).get_values(
    'walkers.x',
)[-1]
np.testing.assert_allclose(np.mean(positions**2) / 1000, 4.0, rtol=0.1, atol=0.0)
