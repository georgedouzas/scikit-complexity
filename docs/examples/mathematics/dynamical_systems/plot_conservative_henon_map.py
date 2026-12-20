"""
# Conservative Hénon map

Hénon's area-preserving map rotates the plane by `2π nu` and adds a quadratic kick. Around the centre at the origin
the orbits trace closed curves, island chains appear further out, and beyond the separatrix of the saddle the orbits
escape: the region of bounded orbits is the dynamic aperture of a particle accelerator.
"""

# %%
# One orbit iterates 1000 steps at Hénon's rotation `cos 2π nu = 0.24`, and the system logs `x` and `y` as time series.
# Orbits from 40 starting points along the `x` axis are logged once as points in the plane, which the blueprint shows
# first.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import cos, pi, sin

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


class ConservativeHenonMapInteraction(Interaction):
    """The laws of hénon's area-preserving quadratic map.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the map moves.

        nu:
            The rotation number of the linear part, in turns.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
        nu: float = 0.2114,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.nu = nu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        nu = context.nu
        self.laws_: list[BaseLaw] = [
            UpdateLaw(x, cos(2 * pi * nu) * x + sin(2 * pi * nu) * (y + x**2)),
            UpdateLaw(y, -sin(2 * pi * nu) * x + cos(2 * pi * nu) * (y + x**2)),
        ]


class ConservativeHenonMapSystem(BaseSystem):
    """Hénon's area-preserving quadratic map.

    The map is a rotation by `2π nu` with a quadratic kick.

    The map is `x' = a x + b y + b x²`, `y' = -b x + a y + a x²` with `a = cos 2π nu` and `b = sin 2π nu` (Dilão 2023,
    Example 3.17 and Exercise 2.8). For `nu` in `(0, 1/2)` the origin is a centre surrounded by invariant curves, and
    `(2 tan(π nu), -2 tan²(π nu))` is a saddle whose manifolds bound the region of bounded orbits, the dynamic aperture
    of accelerator physics. The default `nu` gives `cos 2π nu = 0.24`, the case of Hénon (1969). The system has the
    states `map.x` and `map.y`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        nu:
            The rotation number of the linear part, in turns.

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
        - Hénon 1969
        - Dilão 2023
    """

    _topics = ('discrete map', 'area preserving', 'hamiltonian', 'kam', 'dynamic aperture')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.0,
        nu: float = 0.2114,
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
        self.nu = nu

    def _build_system(self) -> System:
        """Return the system of the map and its laws."""
        return System(
            self.label,
            elements=[Element('map', values={'x': self.x, 'y': self.y})],
            interactions=[ConservativeHenonMapInteraction('conservative_henon', target='map', nu=self.nu)],
        )


SYSTEM = 'conservative_henon_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/phase_space',
            name='phase space',
            visual_bounds=rrb.VisualBounds2D(x_range=[-120, 120], y_range=[-120, 120]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x, y', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=5)
trajectory = ConservativeHenonMapSystem().prepare().simulate(horizon=np.arange(1001), observers=[observer])
orbits = []
for x in np.linspace(0.02, 0.8, 40):
    trajectory = ConservativeHenonMapSystem(x=x).prepare().simulate(horizon=500)
    orbit = np.column_stack([trajectory.get_values('map.x'), trajectory.get_values('map.y')])
    orbits.append(orbit[np.all(np.abs(orbit) < 1.2, axis=1)])
points = np.concatenate(orbits)
observer.recording_.log(
    'phase_space',
    rr.Points2D(100 * points * [1, -1], radii=0.3, colors=[90, 170, 255]),
    static=True,
)
observer.recording_.flush()

# %%
# Dynamic aperture
# ----------------
# For every rotation `nu`, the largest `x0` from which the orbit of `(x0, 0)` stays bounded for 1000 steps, found by
# bisection, is the dynamic aperture (Dilão, Exercise 3.13). It should shrink to 0 as `nu` approaches 0, where the map
# is globally unstable.


def bounded(x, nu):
    """Return whether the orbit of `(x, 0)` stays within 10 of the origin for 1000 steps."""
    trajectory = ConservativeHenonMapSystem(x=x, nu=nu).prepare().simulate(horizon=np.arange(1001))
    return bool(np.all(np.abs(trajectory.get_values('map.x')) < 10))


rotations = np.linspace(0.04, 0.46, 15)
apertures = []
for nu in rotations:
    low, high = 0.0, 2.0
    for _ in range(10):
        low, high = ((low + high) / 2, high) if bounded((low + high) / 2, nu) else (low, (low + high) / 2)
    apertures.append(low)
fig, (phase, aperture) = plt.subplots(1, 2, figsize=(10, 4.5))
for orbit in orbits:
    phase.plot(orbit[:, 0], orbit[:, 1], ',')
phase.set_xlabel('x')
phase.set_ylabel('y')
phase.set_title('Orbits at cos 2π nu = 0.24')
aperture.plot(rotations, apertures, 'o-')
aperture.set_xlabel('rotation nu')
aperture.set_ylabel('largest bounded x0')
aperture.set_title('Dynamic aperture')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the conservative Hénon map keeps its fixed saddle, its
# bounded orbits near the centre, and exponents that sum to zero.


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


check_system(ConservativeHenonMapSystem())

# Check that `(2 tan(π nu), -2 tan²(π nu))` is fixed and orbits near the centre at the origin stay bounded.
nu = 0.2114
tangent = math.tan(math.pi * nu)
saddle = _run(ConservativeHenonMapSystem(x=2 * tangent, y=-2 * tangent**2, nu=nu), 5)
np.testing.assert_allclose(saddle.get_values('map.x'), 2 * tangent, atol=1e-12)
np.testing.assert_allclose(saddle.get_values('map.y'), -2 * tangent**2, atol=1e-12)
orbit = _run(ConservativeHenonMapSystem(x=0.1, y=0.0, nu=nu), 2000)
assert np.hypot(orbit.get_values('map.x'), orbit.get_values('map.y')).max() < 0.2

# Check that the map has two exponents of opposite sign that sum to zero.
exponents = lyapunov(ConservativeHenonMapSystem(x=0.5, y=0.0), kind_params={'until': 5000}).exponents
np.testing.assert_allclose(exponents.sum(), 0.0, rtol=0.0, atol=1e-09)
