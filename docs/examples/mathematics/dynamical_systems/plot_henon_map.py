"""
# Hénon map

The orbit jumps around the plane without repeating and, after a few steps, every point lands on a thin curved band
folded on itself: the Hénon strange attractor, whose bands split into finer bands at every magnification.
"""

# %%
# The map iterates 3000 steps from the origin with the classic parameters `a = 1.4` and `b = 0.3`. The system logs `x`
# and `y` as time series. After the run, the whole orbit is logged once more as points in the plane, and the blueprint
# puts that view of the attractor first, as the primary view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from skcomplex.core.analysis import scaling
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class HenonMapInteraction(Interaction):
    """The laws of the Hénon map `x' = 1 - a x² + y`, `y' = b x`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the map moves.

        a:
            The nonlinearity.

        b:
            The contraction.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
        a: float = 1.4,
        b: float = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        a, b = context.a, context.b
        self.laws_: list[BaseLaw] = [
            UpdateLaw(x, 1 - a * x**2 + y),
            UpdateLaw(y, b * x),
        ]


class HenonMapSystem(BaseSystem):
    """The Hénon map `x' = 1 - a x² + y`, `y' = b x`.

    The map has a fractal strange attractor for its defaults.

    The system has the states `map.x` and `map.y`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        a:
            The nonlinearity.

        b:
            The contraction.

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
        - Hénon 1976
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'discrete map', 'strange attractor')

    def __init__(
        self,
        *,
        x: float = 0.0,
        y: float = 0.0,
        a: float = 1.4,
        b: float = 0.3,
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
        self.a = a
        self.b = b

    def _build_system(self) -> System:
        """Return the system of the map and its laws."""
        return System(
            self.label,
            elements=[Element('map', values={'x': self.x, 'y': self.y})],
            interactions=[HenonMapInteraction('henon', target='map', a=self.a, b=self.b)],
        )


SYSTEM = 'henon_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/attractor',
            name='attractor',
            visual_bounds=rrb.VisualBounds2D(x_range=[-140, 140], y_range=[-60, 60]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x, y', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=12)
trajectory = HenonMapSystem().prepare().simulate(observers=[observer], horizon=3000)
points = np.column_stack([trajectory.get_values('map.x'), -trajectory.get_values('map.y')])[10:]
observer.recording_.log('attractor', rr.Points2D(100 * points, radii=0.5, colors=[90, 170, 255]), static=True)
observer.recording_.flush()

# %%
# Self-similar bands and fractal dimension
# ----------------------------------------
# Zooming into a small box of the attractor should show the same pattern of three bands, one of them double, as the
# whole picture. The correlation sum of the orbit should grow as a power of the radius with the correlation dimension
# close to the 1.21 that Grassberger and Procaccia measured.

orbit = np.column_stack([trajectory.get_values('map.x'), trajectory.get_values('map.y')])[10:]
long_orbit = HenonMapSystem().prepare().simulate(horizon=100_000)
long_orbit = np.column_stack([long_orbit.get_values('map.x'), long_orbit.get_values('map.y')])[10:]
dimension = scaling(long_orbit[:20000], kind='correlation-dimension', random_state=0).exponent
fig, (whole, zoom) = plt.subplots(1, 2, figsize=(10, 4))
whole.plot(orbit[:, 0], orbit[:, 1], ',', color='C0')
whole.add_patch(plt.Rectangle((0.55, 0.15), 0.15, 0.05, fill=False, color='C3'))
whole.set_xlabel('x')
whole.set_ylabel('y')
whole.set_title(f'Attractor, correlation dimension {dimension:.2f}')
box = (long_orbit[:, 0] > 0.55) & (long_orbit[:, 0] < 0.7) & (long_orbit[:, 1] > 0.15) & (long_orbit[:, 1] < 0.2)
zoom.plot(long_orbit[box, 0], long_orbit[box, 1], '.', markersize=1, color='C3')
zoom.set_xlabel('x')
zoom.set_ylabel('y')
zoom.set_title('The red box of 100000 steps: bands within bands')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Hénon map stays within the bounds of its attractor.

check_system(HenonMapSystem())

# Check that the Hénon map stays within its attractor's bounds.
trajectory = HenonMapSystem().prepare().simulate(horizon=np.arange(1001))
assert np.abs(trajectory.get_values('map.x')[100:]).max() < 1.5
assert np.abs(trajectory.get_values('map.y')[100:]).max() < 0.5
