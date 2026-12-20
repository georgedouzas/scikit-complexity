"""
# Doubling map

One hundred points start in an interval of width 0.01 and the doubling map spreads them over the unit interval within
about eight steps. They keep covering it evenly for the whole run, long after floating-point doubling would have sent
every point to 0.
"""

# %%
# The ensemble iterates the map for 100 steps on the fractions `k / q` with the default prime denominator `q`, where the
# system applies `k' = 2k (mod q)` exactly. After the run, the cells of a grid of 25
# bins of `x` (rows, 0 at the bottom) that hold a point at each of the first 30 steps (columns) are logged once as an
# image, a thin line that fans out to fill the column, and the blueprint puts it first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import floor

from shared.checks import check_system
from shared.mathematics.chaotic_ensembles import SkewTentMapSystem
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import mod
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

DOUBLING_DENOMINATOR = 1125899906840747.0


class DoublingMapInteraction(Interaction):
    """The doubling map `x' = 2 x (mod 1)` on the grid of the fractions of denominator `q`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose values `x` the map moves.

        q:
            The denominator of the grid.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'points', q: float = DOUBLING_DENOMINATOR) -> None:
        super().__init__(label)
        self.target = target
        self.q = q

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value, rounded to the grid, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, q = context.target.x, context.q
        self.laws_: list[BaseLaw] = [UpdateLaw(x, mod(2 * floor(q * x + 1 / 2), q) / q)]


class DoublingMapSystem(BaseSystem):
    """An ensemble of the doubling map `x' = 2x (mod 1)`.

    The map is iterated exactly on fractions with an odd denominator.

    In floating point `2x (mod 1)` shifts out one binary digit per step, and every orbit reaches 0 within 53 steps. The
    system keeps every point on the fractions `k / q` of an odd denominator `q` and applies the map to them exactly, `k'
    = 2k (mod q)`, through the update `x' = (2 round(q x) mod q) / q`. The orbits are the exact orbits of these
    fractions. The default `q` is a prime below `2^50` of which 2 is a primitive root, so every orbit except that of 0
    has the period `q - 1`, about `10^15`. The points start in a narrow interval and spread until their histogram
    matches the uniform invariant density. The system has the states `points.x`.

    Args:
        n_points:
            The number of points of the ensemble.

        x:
            The left end of the interval of initial points, which are rounded to the nearest fraction `k / q`.

        spread:
            The width of the interval of initial points.

        q:
            The odd denominator of the fractions the points stay on, an integer below `2^51`.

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
        - Bertin 2021
    """

    _topics = ('chaos', 'discrete map', 'bernoulli shift', 'invariant density')

    def __init__(
        self,
        *,
        n_points: int = 100,
        x: float = 0.4,
        spread: float = 0.01,
        q: float = DOUBLING_DENOMINATOR,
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
        self.n_points = n_points
        self.x = x
        self.spread = spread
        self.q = q

    def _build_system(self) -> System:
        """Return the system of the points and their map."""
        start = (
            np.floor(
                self.q * SkewTentMapSystem._draw_cloud(self.n_points, self.x, self.spread, self.random_state) + 1 / 2,
            )
            / self.q
        )
        return System(
            self.label,
            elements=[Element('points', values={'x': start}, n_members=self.n_points)],
            interactions=[DoublingMapInteraction('doubling', target='points', q=self.q)],
        )


SYSTEM = 'doubling_map'

system = DoublingMapSystem(n_points=100, random_state=0)
# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/spreading',
            name='where the points are, step by step',
            visual_bounds=rrb.VisualBounds2D(x_range=[0, 360], y_range=[0, 300]),
        ),
        rrb.TimeSeriesView(origin='/points', name='x', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=100)
occupied = [np.histogram(row, bins=25, range=(0, 1))[0] > 0 for row in trajectory.get_values('points.x')[:30]]
image = np.where(np.array(occupied).T[::-1, :, None], [255, 170, 40], [20, 20, 30]).astype(np.uint8)
observer.recording_.log('spreading', rr.Image(image.repeat(12, axis=0).repeat(12, axis=1)), static=True)
observer.recording_.flush()

# %%
# Exact orbits against floating-point doubling
# --------------------------------------------
# Doubling a float and dropping its integer part shifts out one of its 53 binary digits, so the same starting points
# iterated with `2x mod 1` in floating point should all reach exactly 0 after about 55 steps. The system's points should
# stay spread, with a flat histogram at the uniform invariant density `p(x) = 1` of Bertin's Exercise 7.2.

values = trajectory.get_values('points.x')
naive = [values[0]]
for _ in range(len(values) - 1):
    naive.append(np.mod(2 * naive[-1], 1.0))
fig, (collapse, density) = plt.subplots(1, 2, figsize=(10, 4))
collapse.plot(trajectory.times, np.mean(np.array(naive) == 0, axis=1), label='floating-point $2x$ mod 1')
collapse.plot(trajectory.times, np.mean(values == 0, axis=1), label='system, exact on $k / q$')
collapse.set_xlabel('step')
collapse.set_ylabel('fraction of points at 0')
collapse.set_title('Floating-point doubling collapses to 0')
collapse.legend()
density.hist(values[20:].ravel(), bins=20, range=(0, 1), density=True, label='system, last 80 steps')
density.axhline(1.0, color='black', label='invariant density $p(x) = 1$')
density.set_ylim(0, 1.5)
density.set_xlabel('x')
density.set_ylabel('density')
density.set_title('The exact orbits stay uniform')
density.legend(loc='lower center')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the doubling map iterates exact fractions and spreads
# its points uniformly.

STEPS = 200


def _assert_uniform(points):
    """Assert that every bin of the histogram of points on the unit interval is within the sampling error."""
    counts, _ = np.histogram(points, bins=BINS, range=(0.0, 1.0))
    expected = points.size / BINS
    error = math.sqrt(points.size * (1 / BINS) * (1 - 1 / BINS))
    assert np.all(np.abs(counts - expected) < STANDARD_DEVIATIONS * error)


BINS = 20


STANDARD_DEVIATIONS = 4


ENSEMBLE_SIZE = 10000


check_system(DoublingMapSystem(n_points=100, random_state=0))

# Check that the doubling map follows `k' = 2k mod q` exactly well beyond the floating-point collapse.
system = DoublingMapSystem(n_points=ENSEMBLE_SIZE, random_state=2).prepare()
denominator = int(system.q)
points = system.simulate(np.arange(STEPS + 1.0)).get_values('points.x')
numerators = [round(value * denominator) for value in points[0]]
for _ in range(STEPS):
    numerators = [2 * numerator % denominator for numerator in numerators]
assert np.array_equal(points[-1], np.array(numerators) / denominator)
assert np.all(points[-1] > 0)
_assert_uniform(points[-1])
