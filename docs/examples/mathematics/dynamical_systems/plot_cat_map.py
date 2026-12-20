"""
# Arnold's cat map

A small square of starting points is stretched along one direction and squeezed along the other at every step, and
wrapped around the torus, so that within a few steps it is drawn into thin parallel stripes that cover the whole unit
square: a mixing map that keeps area.
"""

# %%
# The system runs from one point for 200 steps and logs its coordinates as time series. A grid of 1600 starting points
# in the square `[0.4, 0.6]²`, iterated for 3 steps, is logged once as points coloured by their starting `x`, and the
# blueprint puts this picture of the mixing first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from skcomplex.core.analysis import lyapunov
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import mod
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class CatMapInteraction(Interaction):
    """The laws of arnold's cat map `(x, y) → (2x + y, x + y) (mod 1)`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the map moves.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
    ) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        self.laws_: list[BaseLaw] = [
            UpdateLaw(x, mod(2 * x + y, 1)),
            UpdateLaw(y, mod(x + y, 1)),
        ]


class CatMapSystem(BaseSystem):
    """Arnold's cat map `(x, y) → (2x + y, x + y) (mod 1)`.

    It is an area-preserving hyperbolic map of the torus.

    The system has the states `map.x` and `map.y`.

    Args:
        x:
            The initial first coordinate, between 0 and 1.

        y:
            The initial second coordinate, between 0 and 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Arnold and Avez 1968
        - Dilão 2023
    """

    _topics = ('chaos', 'discrete map', 'mixing', 'hamiltonian')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.3,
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
        self.y = y

    def _build_system(self) -> System:
        """Return the system of the map and its laws."""
        return System(
            self.label,
            elements=[Element('map', values={'x': self.x, 'y': self.y})],
            interactions=[CatMapInteraction('cat', target='map')],
        )


SYSTEM = 'cat_map'
STEPS = 3

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/mixing',
            name='square after 3 steps',
            visual_bounds=rrb.VisualBounds2D(x_range=[-2, 102], y_range=[-102, 2]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x, y', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CatMapSystem().prepare().simulate(horizon=np.arange(201), observers=[observer])
grid = np.linspace(0.4, 0.6, 40)
starts = np.array([(x, y) for x in grid for y in grid])
runs = [CatMapSystem(x=x, y=y).prepare().simulate(horizon=6) for x, y in starts]
x = np.array([run.get_values('map.x') for run in runs])
y = np.array([run.get_values('map.y') for run in runs])
colors = plt.get_cmap('plasma')((starts[:, 0] - 0.4) / 0.2)[:, :3]
observer.recording_.log(
    'mixing',
    rr.Points2D(np.column_stack([100 * x[:, STEPS], -100 * y[:, STEPS]]), radii=0.5, colors=colors),
    static=True,
)
observer.recording_.flush()

# %%
# Stretching and mixing
# ---------------------
# The map is linear with the eigenvalues `φ²` and `1 / φ²`, `φ` the golden mean, so its Lyapunov exponents should be
# `± 2 ln φ ≈ ± 0.962` and the square should be stretched about 2.6 times per step. Once the stripes are thinner than
# a cell, the share of the 100 cells of a 10 by 10 grid that the points occupy should approach 1.

exponents = lyapunov(CatMapSystem(), kind_params={'until': 2000}).exponents
cells = [len(set(zip((10 * x[:, step]).astype(int), (10 * y[:, step]).astype(int), strict=True))) for step in range(7)]
fig, (snapshots, occupied) = plt.subplots(1, 2, figsize=(10, 4.5))
for step in (0, 1, STEPS):
    snapshots.scatter(x[:, step], y[:, step], s=1, c=colors)
snapshots.set_xlim(0, 1)
snapshots.set_ylim(0, 1)
snapshots.set_xlabel('x')
snapshots.set_ylabel('y')
snapshots.set_title(f'Steps 0, 1, 3; exponents {exponents[0]:.3f}, {exponents[1]:.3f}')
occupied.plot(range(7), np.array(cells) / 100, 'o-')
occupied.set_xlabel('step')
occupied.set_ylabel('share of cells occupied')
occupied.set_title('The square spreads over the torus')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the cat map sends `(1/2, 1/2)` around an orbit of period
# 3.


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


check_system(CatMapSystem())

# Check that the cat map sends `(1/2, 1/2)` around an orbit of period 3.
trajectory = _run(CatMapSystem(x=0.5, y=0.5), 3)
np.testing.assert_allclose([trajectory.get_values('map.x')[3], trajectory.get_values('map.y')[3]], [0.5, 0.5])
assert trajectory.get_values('map.y')[1] == 0.0
