"""
# Baker map

When the two bands it stacks are thinner than the square, `lambda_a + lambda_b < 1`, the generalized baker map
contracts area, and the orbit settles on a strange attractor: horizontal lines stacked like a Cantor set in `y`,
gaps within gaps, uniform along `x`.
"""

# %%
# The map cuts the square at `alpha = 0.4` and squeezes the two pieces into bands of heights 0.25 and 0.4, and the
# system logs `x` and `y` as time series over 20000 steps. After the run, the whole orbit is logged once more as points
# in the square, and the blueprint puts this view of the attractor first, as the primary view.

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
from skcomplex.core.components.laws.utils import where
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class BakerMapInteraction(Interaction):
    """The laws of the generalized baker map.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the map moves.

        alpha:
            The position of the cut.

        lambda_a:
            The height of the bottom band.

        lambda_b:
            The height of the top band.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
        alpha: float = 1 / 3,
        lambda_a: float = 1 / 3,
        lambda_b: float = 2 / 3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.lambda_a = lambda_a
        self.lambda_b = lambda_b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        alpha, lambda_a, lambda_b = context.alpha, context.lambda_a, context.lambda_b
        self.laws_: list[BaseLaw] = [
            UpdateLaw(
                x,
                where(
                    x < alpha,
                    x / alpha,
                    (x - alpha) / (1 - alpha),
                ),
            ),
            UpdateLaw(
                y,
                where(
                    x < alpha,
                    lambda_a * y,
                    1 - lambda_b + lambda_b * y,
                ),
            ),
        ]


class BakerMapSystem(BaseSystem):
    """The generalized baker map.

    The map stretches the unit square along `x` and stacks the two pieces in `y`.

    The strip `x < alpha` is stretched by `1 / alpha` and squeezed into the bottom band of height `lambda_a`, and the
    rest is stretched by `1 / (1 - alpha)` and squeezed into the top band of height `lambda_b`. The map preserves area
    when `lambda_a = alpha` and `lambda_b = 1 - alpha`, and it has a fractal attractor when `lambda_a + lambda_b < 1`.
    The system has the states `map.x` and `map.y`.

    Args:
        x:
            The initial stretched coordinate.

        y:
            The initial squeezed coordinate.

        alpha:
            The position of the cut.

        lambda_a:
            The height of the bottom band.

        lambda_b:
            The height of the top band.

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
        - Farmer, Ott, and Yorke 1983
        - Datseris and Parlitz 2022
        - Lindgren 2024
    """

    _topics = ('chaos', 'discrete map', 'mixing', 'fractal')

    def __init__(
        self,
        *,
        x: float = 0.2,
        y: float = 0.3,
        alpha: float = 1 / 3,
        lambda_a: float = 1 / 3,
        lambda_b: float = 2 / 3,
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
        self.alpha = alpha
        self.lambda_a = lambda_a
        self.lambda_b = lambda_b

    def _build_system(self) -> System:
        """Return the system of the map and its laws."""
        return System(
            self.label,
            elements=[Element('map', values={'x': self.x, 'y': self.y})],
            interactions=[
                BakerMapInteraction(
                    'baker',
                    target='map',
                    alpha=self.alpha,
                    lambda_a=self.lambda_a,
                    lambda_b=self.lambda_b,
                ),
            ],
        )


SYSTEM = 'baker_map'
ALPHA, LAMBDA_A, LAMBDA_B = 0.4, 0.25, 0.4

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/attractor',
            name='attractor',
            visual_bounds=rrb.VisualBounds2D(x_range=[-2, 102], y_range=[-102, 2]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x, y', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = BakerMapSystem(alpha=ALPHA, lambda_a=LAMBDA_A, lambda_b=LAMBDA_B)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=80)
trajectory = system.prepare().simulate(observers=[observer], horizon=20000)
x, y = trajectory.get_values('map.x')[20:], trajectory.get_values('map.y')[20:]
observer.recording_.log(
    'attractor',
    rr.Points2D(np.column_stack([100 * x, -100 * y]), radii=0.15, colors=[90, 170, 255]),
    static=True,
)
observer.recording_.flush()

# %%
# Cantor set and dimension
# ------------------------
# The density of `y` should be a multifractal Cantor measure, with the gap between the bands `[0, 0.25]` and
# `[0.6, 1]` repeated at every scale. The Lyapunov exponents should be `-alpha ln alpha - (1 - alpha) ln (1 - alpha)`
# and `alpha ln lambda_a + (1 - alpha) ln lambda_b`, and the Kaplan-Yorke dimension they give should match the
# information dimension `1 + λ1 / |λ2|` of Farmer, Ott, and Yorke.

found = lyapunov(system, kind_params={'until': 20000})
exponents = found.exponents
expected = [
    -ALPHA * np.log(ALPHA) - (1 - ALPHA) * np.log(1 - ALPHA),
    ALPHA * np.log(LAMBDA_A) + (1 - ALPHA) * np.log(LAMBDA_B),
]
fig, (density, cantor) = plt.subplots(1, 2, figsize=(11, 4))
density.hist(y, bins=300, density=True)
density.set_xlabel('y')
density.set_ylabel('density')
density.set_title('Cantor measure along y')
cantor.plot(x, y, ',', alpha=0.5)
cantor.set_ylim(0.6, 0.76)
cantor.set_xlabel('x')
cantor.set_ylabel('y')
cantor.set_title(
    f'Zoom: Kaplan-Yorke dimension {found.kaplan_yorke_dimension:.3f}, '
    f'expected {1 + expected[0] / abs(expected[1]):.3f}',
)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the dissipative baker map leaves an empty band between
# its two images that the area-preserving one fills.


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


check_system(BakerMapSystem(alpha=ALPHA, lambda_a=LAMBDA_A, lambda_b=LAMBDA_B))

# Check that the dissipative baker map leaves the band between its two images empty.
y = _run(BakerMapSystem(x=0.2, y=0.5, alpha=0.4, lambda_a=0.3, lambda_b=0.3), 300).get_values('map.y')[20:]
assert not np.any((y > 0.3 + 1e-9) & (y < 0.7 - 1e-9))
y = _run(BakerMapSystem(x=0.2, y=0.5), 300).get_values('map.y')[20:]
assert np.any((y > 0.4) & (y < 0.6))
