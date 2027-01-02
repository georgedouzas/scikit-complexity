"""
# Circle map

The average rotation per step, the winding number, locks onto rational values `p / q` over whole intervals of the bare
rotation `Omega`, the Arnold tongues. At the critical nonlinearity `K = 1` the plateaus fill the interval up to a set of
measure zero and the winding number climbs a devil's staircase.
"""

# %%
# The map runs at `Omega = 0.25`, `K = 0.9`, inside the tongue of winding number 1 / 4, and the system logs the angle as
# a time series. The winding number at `K = 1` over 201 values of `Omega`, averaged over 500 steps after a transient of
# 100, is logged once as points, and the blueprint puts this staircase first, as the primary view.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import pi, sin

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.analysis import rotation_number
from skcomplex.components.laws.utils import mod
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.experiments import orbit_diagram
from skcomplex.types import Observable


class CircleMapSystem(DynamicalSystem):
    """The sine circle map `θ' = θ + Ω - K / (2π) sin 2πθ (mod 1)`.

    The map locks into Arnold tongues.

    The system has the state `map.theta`.

    Args:
        theta:
            The initial angle, as a fraction of a turn.

        Omega:
            The bare rotation per step.

        K:
            The nonlinearity, invertible below 1.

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
        - Arnold 1965
        - Datseris and Parlitz 2022
        - Dilão 2023
    """

    _topics = ('discrete map', 'mode locking', 'arnold tongues')

    def __init__(
        self,
        *,
        theta: float = 0.0,
        Omega: float = 0.25,
        K: float = 0.9,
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
            element='map',
            time='discrete',
            label=label,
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
        self.theta = theta
        self.Omega = Omega
        self.K = K

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state."""
        return {
            'theta': self.theta,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the constants of the equations."""
        return {
            'Omega': self.Omega,
            'K': self.K,
        }

    def _get_equations(self) -> Equations:
        """Return the sine circle map `θ' = θ + Ω - K / (2π) sin 2πθ (mod 1)`."""
        return {
            'theta': lambda s: mod(
                s.get_value('map.theta')
                + s.get_value('Omega')
                - s.get_value('K') / (2 * pi) * sin(2 * pi * s.get_value('map.theta')),
                1,
            ),
        }


SYSTEM = 'circle_map'


def winding_numbers(rotations, K):
    """Return the mean rotation per step of the lifted map after a transient, for every bare rotation."""
    diagram = orbit_diagram(CircleMapSystem(K=K), 'Omega', rotations, 'map.theta', transient=100, keep=500)
    return np.array(
        [
            np.mean(Omega - K / (2 * np.pi) * np.sin(2 * np.pi * theta))
            for Omega, theta in zip(rotations, diagram.points, strict=True)
        ],
    )


# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/staircase',
            name='winding number at K = 1',
            visual_bounds=rrb.VisualBounds2D(x_range=[-3, 103], y_range=[-103, 3]),
        ),
        rrb.TimeSeriesView(origin='/map', name='angle', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CircleMapSystem().prepare().simulate(observers=[observer], horizon=100)
rotations = np.linspace(0.0, 1.0, 201)
critical = winding_numbers(rotations, K=1.0)
points = np.column_stack([100 * rotations, -100 * critical])
observer.recording_.log('staircase', rr.Points2D(points, radii=0.6, colors=[255, 170, 40]), static=True)
observer.recording_.flush()

# %%
# Mode locking grows with the nonlinearity
# ----------------------------------------
# Without nonlinearity the winding number should equal `Omega`. As `K` grows, plateaus at `0`, `1 / 2`, `1 / 3`,
# `1 / 4` and other rationals should widen, and the share of `Omega` on a plateau should
# grow steadily with `K`. It tends to 1 at `K = 1` only in the limit of a fine grid and long averages, since most of the
# locked measure there sits in very narrow tongues. This grid of 201 values catches about half of it.

strengths = [0.0, 0.25, 0.5, 0.75, 1.0]
windings = {K: critical if K == 1.0 else winding_numbers(rotations, K=K) for K in strengths}
fig, (staircases, locked) = plt.subplots(1, 2, figsize=(11, 4))
for K in (0.0, 0.5, 1.0):
    staircases.plot(rotations, windings[K], label=f"K = {K}")
for value in (1 / 4, 1 / 3, 1 / 2):
    staircases.axhline(value, color='gray', linewidth=0.5)
staircases.set_xlabel(r'bare rotation $\Omega$')
staircases.set_ylabel('winding number')
staircases.set_title("Devil's staircase")
staircases.legend()
shares = [np.mean(np.abs(np.diff(windings[K])) < 1e-3) for K in strengths]
locked.plot(strengths, shares, 'o-')
locked.set_xlabel('nonlinearity K')
locked.set_ylabel(r'share of $\Omega$ on a plateau')
locked.set_title('Arnold tongues widen with K')
fig.tight_layout()
plt.show()

# %%
# Winding numbers from the phase
# ------------------------------
# `rotation_number` reads the winding number from the angle alone: it unwraps the angle, which lives on the period 1
# and turns by about `Omega` per step, and fits its slope after a transient. Over 41 values of `Omega` at `K = 1` its
# winding numbers should fall on the staircase computed above from the lifted map.

coarse = np.linspace(0.0, 1.0, 41)
read = []
for Omega in coarse:
    run = CircleMapSystem(K=1.0, Omega=Omega).prepare().simulate(horizon=600)
    settings = {'period': 1.0, 'expected_step': Omega, 'transient': 100}
    read.append(rotation_number(run, variables=['map.theta'], kind_params=settings).winding_numbers[0])
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(rotations, critical, color='tab:orange', label='lifted map')
ax.plot(coarse, read, 'o', color='tab:blue', markersize=4, label='rotation_number')
ax.set_xlabel(r'bare rotation $\Omega$')
ax.set_ylabel('winding number')
ax.set_title("Devil's staircase at K = 1")
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the circle map without nonlinearity is a rotation.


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


check_system(CircleMapSystem())

# Check that the circle map without nonlinearity is a rotation of period 4 for a quarter turn.
theta = _run(CircleMapSystem(theta=0.1, Omega=0.25, K=0.0), 8).get_values('map.theta')
np.testing.assert_allclose(theta[4], theta[0], atol=1e-12)
np.testing.assert_allclose(theta[1], 0.35, atol=1e-12)
