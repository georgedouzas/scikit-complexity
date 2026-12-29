"""
# Rössler's towel map

The orbit of this three-dimensional map fills a crumpled sheet, a towel, that is stretched in two directions and
squeezed in the third at every step: hyperchaos, with two positive Lyapunov exponents instead of one.
"""

# %%
# The map runs for 6000 steps from its default start, and the system logs `x`, `y`, and `z` as time series. After the
# run, the orbit is logged once more as points in three dimensions, with `y` stretched four times to show the
# folds, and the blueprint puts this view of the attractor first, as the primary view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class TowelMapInteraction(Interaction):
    """The laws of rössler's towel map.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x`, `y`, and `z` the map moves.

        a:
            The growth rate of the first logistic coordinate.

        b:
            The growth rate of the third logistic coordinate.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
        a: float = 3.8,
        b: float = 3.78,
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
        x, y, z = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
        )
        a, b = context.get_value('a'), context.get_value('b')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=x, update=a * x * (1 - x) - 0.05 * (y + 0.35) * (1 - 2 * z)),
            DynamicLaw(target=y, update=0.1 * ((y + 0.35) * (1 - 2 * z) - 1) * (1 - 1.9 * x)),
            DynamicLaw(target=z, update=b * z * (1 - z) + 0.2 * y),
        ]


class TowelMapSystem(BaseSystem):
    """Rössler's towel map.

    It is a three-dimensional map with two positive Lyapunov exponents.

    `x' = a x (1 - x) - 0.05 (y + 0.35)(1 - 2z)`, `y' = 0.1 ((y + 0.35)(1 - 2z) - 1)(1 - 1.9 x)`, and `z' = b z (1 - z)
    + 0.2 y`. The system has the states `map.x`, `map.y`, and `map.z`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate.

        a:
            The growth rate of the first logistic coordinate.

        b:
            The growth rate of the third logistic coordinate.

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
        - Rössler 1979
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'discrete map', 'hyperchaos')

    def __init__(
        self,
        *,
        x: float = 0.085,
        y: float = -0.121,
        z: float = 0.075,
        a: float = 3.8,
        b: float = 3.78,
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
        self.z = z
        self.a = a
        self.b = b

    def _build_system(self) -> System:
        """Return the system of the map and its laws."""
        return System(
            self.label,
            components=[
                Element('map', states={'x': self.x, 'y': self.y, 'z': self.z}),
                TowelMapInteraction('towel', target='map', a=self.a, b=self.b),
            ],
        )


SYSTEM = 'towel_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
camera = rrb.EyeControls3D(position=(1.25, -0.95, 0.95), look_target=(0.55, 0.0, 0.55), eye_up=(0.0, 0.0, 1.0))
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='attractor', eye_controls=camera, line_grid=False),
        rrb.TimeSeriesView(origin='/map', name='x, y, z', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=24)
trajectory = TowelMapSystem().prepare().simulate(observers=[observer], horizon=6000)
points = np.column_stack([trajectory.get_values(f'map.{name}') for name in 'xyz'])[50:]
colors = plt.get_cmap('plasma')(points[:, 1] / np.ptp(points[:, 1]) - points[:, 1].min() / np.ptp(points[:, 1]))
observer.recording_.log('attractor', rr.Points3D(points * [1, 4, 1], radii=0.004, colors=colors[:, :3]), static=True)
observer.recording_.flush()

# %%
# Two positive exponents
# ----------------------
# The Lyapunov spectrum should have two positive exponents and one strongly negative one, about 0.4, 0.4, and
# -3.3, and the Kaplan-Yorke dimension they give should lie between 2 and 3, a sheet folded on itself.

found = lyapunov(TowelMapSystem(), kind_params={'until': 20000})
exponents = found.exponents
fig, (sheet, spectrum) = plt.subplots(1, 2, figsize=(10, 4))
sheet.scatter(points[:, 0], points[:, 2], s=0.3, c=colors)
sheet.set_xlabel('x')
sheet.set_ylabel('z')
sheet.set_title('The towel seen along y')
spectrum.bar(range(1, 4), exponents, color=['C3', 'C3', 'C0'])
spectrum.axhline(0, color='black', linewidth=0.8)
spectrum.set_xticks(range(1, 4))
spectrum.set_xlabel('exponent index')
spectrum.set_ylabel('Lyapunov exponent per step')
spectrum.set_title(
    f'{exponents[0]:.2f}, {exponents[1]:.2f}, {exponents[2]:.2f}; dimension {found.kaplan_yorke_dimension:.2f}',
)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and Rössler's towel map is hyperchaotic.

check_system(TowelMapSystem())

# Check that Rössler's towel map has two positive Lyapunov exponents.
exponents = lyapunov(TowelMapSystem(), kind_params={'until': 5000}).exponents
assert exponents[1] > 0.1
assert exponents[2] < 0
