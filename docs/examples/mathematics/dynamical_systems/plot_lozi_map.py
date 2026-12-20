"""
# Lozi map

The Lozi map replaces the parabola of the Hénon map with a corner, `x' = 1 + y - a |x|`, so its strange attractor is
built of straight segments folded at sharp angles instead of curved bands.
"""

# %%
# The map iterates 3000 steps from the origin with Lozi's parameters `a = 1.7` and `b = 0.5`, and the system logs `x`
# and `y` as time series. After the run, the orbit is logged once more as points in the plane, which the blueprint
# shows first.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import abs_symbolic

from shared.checks import check_system
from skcomplex.core.analysis import lyapunov
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class LoziMapInteraction(Interaction):
    """The laws of the Lozi map `x' = 1 + y - a |x|`, `y' = b x`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the map moves.

        a:
            The slope of the fold.

        b:
            The contraction.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
        a: float = 1.7,
        b: float = 0.5,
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
            UpdateLaw(x, 1 + y - a * abs_symbolic(x)),
            UpdateLaw(y, b * x),
        ]


class LoziMapSystem(BaseSystem):
    """The Lozi map `x' = 1 + y - a |x|`, `y' = b x`.

    It is the piecewise linear Hénon map with a strange attractor.

    The fold of the Hénon map becomes a corner, so the attractor is made of straight segments, and for the defaults of
    Lozi (1978) the orbit is chaotic (Dilão 2023, Exercise 3.16). The system has the states `map.x` and `map.y`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        a:
            The slope of the fold.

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
        - Lozi 1978
        - Dilão 2023
    """

    _topics = ('chaos', 'discrete map', 'strange attractor', 'piecewise linear')

    def __init__(
        self,
        *,
        x: float = 0.0,
        y: float = 0.0,
        a: float = 1.7,
        b: float = 0.5,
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
            interactions=[LoziMapInteraction('lozi', target='map', a=self.a, b=self.b)],
        )


SYSTEM = 'lozi_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/attractor',
            name='attractor',
            visual_bounds=rrb.VisualBounds2D(x_range=[-140, 140], y_range=[-70, 70]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x, y', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=12)
trajectory = LoziMapSystem().prepare().simulate(observers=[observer], horizon=3000)
points = np.column_stack([trajectory.get_values('map.x'), -trajectory.get_values('map.y')])[10:]
observer.recording_.log('attractor', rr.Points2D(100 * points, radii=0.5, colors=[90, 170, 255]), static=True)
observer.recording_.flush()

# %%
# Lyapunov exponents along the slope
# ----------------------------------
# The map is piecewise linear, so its Jacobian has determinant `-b` everywhere and the two exponents should always sum
# to `ln b`. The largest exponent should be positive over a wide band of slopes `a`, near 0.47 at `a = 1.7`.

slopes = np.linspace(1.2, 1.8, 13)
spectra = np.array(
    [lyapunov(LoziMapSystem(), kind_params={'until': 5000, 'parameters': {'lozi.a': a}}).exponents for a in slopes],
)
fig, (attractor, exponent_axes) = plt.subplots(1, 2, figsize=(10, 4))
attractor.plot(points[:, 0], -points[:, 1], ',', color='C0')
attractor.set_xlabel('x')
attractor.set_ylabel('y')
attractor.set_title('Attractor at a = 1.7, b = 0.5')
exponent_axes.plot(slopes, spectra[:, 0], 'o-', label='largest')
exponent_axes.plot(slopes, spectra.sum(axis=1), 's-', label='sum')
exponent_axes.axhline(np.log(0.5), color='black', linestyle=':', label='ln b')
exponent_axes.set_xlabel('slope a')
exponent_axes.set_ylabel('Lyapunov exponent')
exponent_axes.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Lozi map has the Lyapunov exponents of its
# attractor.

check_system(LoziMapSystem())

# Check that the Lozi map has the exponents near 0.47 and -1.16 of its attractor for `a = 1.7`, `b = 0.5`.
exponents = lyapunov(LoziMapSystem(), kind_params={'until': 10000}).exponents
np.testing.assert_allclose(exponents, [0.47, -1.16], atol=0.03)
