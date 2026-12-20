"""
# Fermi-Ulam map

A ball bounces between a fixed wall and a wall that oscillates in time. Each bounce changes the speed by the speed of
the moving wall, and the time to the next bounce depends on the new speed: at low speeds the motion is chaotic, and at
high speeds invariant curves bound it, so the ball is never accelerated without limit.
"""

# %%
# One orbit iterates 1000 bounces from `u = 0.5`, and the system logs `u` and `θ` as time series. Orbits from a grid of
# starting speeds and phases are logged once as points in the plane of phase and speed, which the blueprint shows
# first.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import abs_symbolic, pi, sin

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import mod
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class FermiUlamMapInteraction(Interaction):
    """The laws of the Fermi-Ulam map of a ball bouncing between two walls.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `u` and `theta` the map moves.

        epsilon:
            The amplitude of the speed the oscillating wall gives the ball.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
        epsilon: float = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        u, theta = context.target.u, context.target.theta
        epsilon = context.epsilon
        self.laws_: list[BaseLaw] = [
            UpdateLaw(u, abs_symbolic(u + epsilon * sin(theta))),
            UpdateLaw(
                theta,
                mod(
                    theta + 2 * pi / abs_symbolic(u + epsilon * sin(theta)),
                    2 * pi,
                ),
            ),
        ]


class FermiUlamMapSystem(BaseSystem):
    """The Fermi-Ulam map of a ball bouncing between two walls.

    One wall is fixed and the other oscillates in time.

    The speed and the phase of the wall at a bounce follow `u' = |u + ε sin θ|`, `θ' = θ + 2π / u' (mod 2π)`, an
    area-preserving map with a mixed state space like the standard map (Datseris and Parlitz 2022, Exercise 1.11). The
    points `θ = 0` and `θ = π` at the speeds `u = 1 / m` are its fixed points. The system has the states `map.u` and
    `map.theta`.

    Args:
        u:
            The initial speed of the ball, positive.

        theta:
            The initial phase of the oscillating wall.

        epsilon:
            The amplitude of the speed the oscillating wall gives the ball.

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
        - Ulam 1961
        - Lichtenberg and Lieberman 1992
        - Datseris and Parlitz 2022
    """

    _topics = ('discrete map', 'area preserving', 'billiard', 'fermi acceleration')

    def __init__(
        self,
        *,
        u: float = 0.5,
        theta: float = 1.0,
        epsilon: float = 0.1,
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
        self.u = u
        self.theta = theta
        self.epsilon = epsilon

    def _build_system(self) -> System:
        """Return the system of the map and its laws."""
        return System(
            self.label,
            elements=[Element('map', values={'u': self.u, 'theta': self.theta})],
            interactions=[FermiUlamMapInteraction('fermi_ulam', target='map', epsilon=self.epsilon)],
        )


SYSTEM = 'fermi_ulam_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/phase_space',
            name='phase space',
            visual_bounds=rrb.VisualBounds2D(x_range=[-5, 640], y_range=[-160, 5]),
        ),
        rrb.TimeSeriesView(origin='/map', name='u, θ', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=5)
trajectory = FermiUlamMapSystem().prepare().simulate(horizon=np.arange(1001), observers=[observer])
orbits = []
for u in np.linspace(0.1, 1.5, 12):
    for theta in np.linspace(0.0, 2 * np.pi, 4, endpoint=False):
        trajectory = FermiUlamMapSystem(u=u, theta=theta).prepare().simulate(horizon=400)
        orbits.append(np.column_stack([trajectory.get_values('map.theta'), trajectory.get_values('map.u')]))
points = np.concatenate(orbits)
points = points[points[:, 1] < 1.6]
observer.recording_.log(
    'phase_space',
    rr.Points2D(100 * points * [1, -1], radii=0.4, colors=[90, 170, 255]),
    static=True,
)
observer.recording_.flush()

# %%
# The chaotic sea grows with the amplitude
# ----------------------------------------
# The chaotic orbit from the slowest start should reach higher speeds when the wall moves more, up to the first
# invariant curve that spans all phases, and the fixed points at `u = 1 / m` should sit inside islands.

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for axis, epsilon in zip(axes, (0.05, 0.1, 0.2), strict=True):
    for u in np.linspace(0.05, 1.5, 15):
        trajectory = FermiUlamMapSystem(u=u, theta=1.0, epsilon=epsilon).prepare().simulate(horizon=500)
        axis.plot(trajectory.get_values('map.theta'), trajectory.get_values('map.u'), ',')
    axis.set_ylim(0, 1.6)
    axis.set_xlabel('phase θ')
    axis.set_title(f'ε = {epsilon}')
axes[0].set_ylabel('speed u')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the speeds `1 / m` at the phases 0 and π are fixed
# points of the Fermi-Ulam map.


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


check_system(FermiUlamMapSystem())

# Check that the speeds `1 / m` at the phases 0 and π are fixed points of the Fermi-Ulam map.
for speed, phase in ((0.5, 0.0), (1.0, math.pi), (1 / 3, 0.0)):
    trajectory = _run(FermiUlamMapSystem(u=speed, theta=phase, epsilon=0.1), 5)
    np.testing.assert_allclose(trajectory.get_values('map.u'), speed, atol=1e-12)
    np.testing.assert_allclose(np.cos(trajectory.get_values('map.theta')), math.cos(phase), atol=1e-9)
