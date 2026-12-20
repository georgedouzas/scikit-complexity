"""
# Sprott jerk

The jerk equation `x''' = -A x'' - x' + |x| - 1` has a single nonlinearity, an absolute value, yet at `A = 0.6` its
trajectory in the space of position, velocity, and acceleration never settles: it loops around a folded band, a
strange attractor of one of the simplest chaotic flows.
"""

# %%
# The run lasts 300 time units from rest with unit acceleration, and the system logs `x` and its two derivatives as time
# series. After the run, the trajectory in `(x, x', x'')` is logged once more as a line in three dimensions, and the
# blueprint puts this view of the attractor first, as the primary view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import abs_symbolic
from scipy.signal import find_peaks

from shared.checks import check_system
from skcomplex.core.analysis import lyapunov
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class SprottJerkInteraction(Interaction):
    """The law of Sprott's jerk equation `x''' = -A x'' - x' + |x| - 1`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose position `x` the equation moves.

        A:
            The damping of the second derivative.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role = 'jerk', A: float = 0.6) -> None:
        super().__init__(label)
        self.target = target
        self.A = A

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the third derivative of the position as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, t = context.target.x, context.t
        jerk = -context.A * x.diff(t, 2) - x.diff(t) + abs_symbolic(x) - 1
        self.laws_: list[BaseLaw] = [RateLaw(x.diff(t, 3), jerk)]


class SprottJerkSystem(BaseSystem):
    """Sprott's jerk equation `x''' = -A x'' - x' + |x| - 1`, chaotic near A = 0.6.

    The system has the state `jerk.x` of order 3 and its derivatives `jerk.x'` and `jerk.x''`.

    Args:
        x:
            The initial position.

        velocity:
            The initial first derivative.

        acceleration:
            The initial second derivative.

        A:
            The damping of the second derivative.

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
        - Sprott 1997
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'third order')

    def __init__(
        self,
        *,
        x: float = 0.0,
        velocity: float = 0.0,
        acceleration: float = 1.0,
        A: float = 0.6,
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
        self.velocity = velocity
        self.acceleration = acceleration
        self.A = A

    def _build_system(self) -> System:
        """Return the system of the jerk equation."""
        return System(
            self.label,
            elements=[Element('jerk', values={'x': self.x, "x'": self.velocity, "x''": self.acceleration})],
            interactions=[SprottJerkInteraction('jerk_law', target='jerk', A=self.A)],
        )


SYSTEM = 'sprott_jerk'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='attractor', line_grid=False),
        rrb.TimeSeriesView(origin='/jerk', name='x and derivatives', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=12)
trajectory = SprottJerkSystem().prepare().simulate(observers=[observer], horizon=np.arange(3001) * 0.1)
points = np.column_stack([trajectory.get_values(name) for name in ('jerk.x', "jerk.x'", "jerk.x''")])[200:]
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.01, colors=[255, 170, 40]), static=True)
observer.recording_.flush()

# %%
# Return map and Lyapunov exponents
# ---------------------------------
# Successive maxima of `x` should lie close to a single curve, the trace of the fold of the band. The largest Lyapunov
# exponent should be positive, near the 0.036 that Sprott reports, and the exponents should sum to the divergence `-A`.

x = SprottJerkSystem().prepare().simulate(horizon=np.arange(60001) * 0.05).get_values('jerk.x')[2000:]
maxima = x[find_peaks(x)[0]]
# The symbolic Jacobian of `|x|` divides by `|x|`, so the tangent dynamics start off `x = 0` (see fix-core-defects).
exponents = lyapunov(SprottJerkSystem(x=0.1), kind_params={'until': 3000}).exponents
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot(maxima[:-1], maxima[1:], '.', markersize=4)
ax.set_xlabel('maximum $x_n$')
ax.set_ylabel('next maximum $x_{n+1}$')
ax.set_title(f'Return map; exponents {exponents[0]:.3f}, {exponents[1]:.3f}, {exponents[2]:.3f}')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the jerk equation stays on its bounded attractor.

check_system(SprottJerkSystem())

# Check that Sprott's jerk equation stays on its bounded attractor.
x = SprottJerkSystem().prepare().simulate(horizon=np.arange(2001) * 0.1).get_values('jerk.x')
assert np.all(np.isfinite(x))
assert np.abs(x).max() < 10
