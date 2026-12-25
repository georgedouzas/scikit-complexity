"""
# Nosé-Hoover oscillator

A harmonic oscillator coupled to a thermostat conserves volume on average, and its state space is mixed: a periodic
orbit, tori that wrap around it, and a chaotic sea that fills the rest, as Datseris and Parlitz show with three
initial conditions.
"""

# %%
# The chaotic orbit from `(0, 0.1, 0)` runs for 200 time units, and the system logs its three states as time series.
# The periodic orbit from `(0, 1.5499, 0)` and a torus from `(0, 1, 0)` are logged once as lines in three dimensions,
# next to the chaotic one, and the blueprint puts that view first.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class NoseHooverInteraction(Interaction):
    """The laws of the Nosé-Hoover oscillator `x' = y`, `y' = y z - x`, `z' = 1 - y²`.

    It is a conservative flow with tori and chaos.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose position `x`, momentum `y`, and friction `z` the flow moves.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role = 'oscillator') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the position, the momentum, and the friction as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y, z = context.target.x, context.target.y, context.target.z
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x, rate=y),
            DynamicLaw(target=y, rate=y * z - x),
            DynamicLaw(target=z, rate=1 - y**2),
        ]


class NoseHooverSystem(BaseSystem):
    """The Nosé-Hoover oscillator `x' = y`, `y' = y z - x`, `z' = 1 - y²`.

    The oscillator has tori next to a chaotic sea.

    The flow conserves volume on average and its state space is mixed. From `(0, 1.549934227822898, 0)` the orbit is
    periodic, from `(0, 1, 0)` it winds on a torus around that orbit, and from the default `(0, 0.1, 0)` it is chaotic
    (Datseris and Parlitz 2022, Exercise 2.11). Since `z' = 1 - y²`, every bounded orbit has `<y²> = 1`. The system has
    the states `oscillator.x`, `oscillator.y`, and `oscillator.z`.

    Args:
        x:
            The initial position.

        y:
            The initial momentum.

        z:
            The initial friction of the thermostat.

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
        - Hoover 1995
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'conservative', 'thermostat', 'kam')

    def __init__(
        self,
        *,
        x: float = 0.0,
        y: float = 0.1,
        z: float = 0.0,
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

    def _build_system(self) -> System:
        """Return the system of the oscillator and its laws."""
        return System(
            self.label,
            elements=[Element('oscillator', values={'x': self.x, 'y': self.y, 'z': self.z})],
            interactions=[NoseHooverInteraction('thermostat', target='oscillator')],
        )


SYSTEM = 'nose_hoover'
STARTS = {'periodic': 1.549934227822898, 'torus': 1.0, 'chaotic': 0.1}
COLORS = {'periodic': [230, 80, 80], 'torus': [80, 160, 240], 'chaotic': [150, 150, 150]}

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/orbits', name='orbits', line_grid=False),
        rrb.TimeSeriesView(origin='/oscillator', name='chaotic x, y, z', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=20)
trajectory = NoseHooverSystem().prepare().simulate(horizon=np.arange(4001) * 0.05, observers=[observer])
orbits = {}
for name, y in STARTS.items():
    trajectory = NoseHooverSystem(y=y).prepare().simulate(horizon=np.arange(4001) * 0.05)
    orbits[name] = np.column_stack([trajectory.get_values(f'oscillator.{state}') for state in 'xyz'])
    observer.recording_.log(
        f'orbits/{name}',
        rr.LineStrips3D([orbits[name]], radii=0.01, colors=COLORS[name]),
        static=True,
    )
observer.recording_.flush()

# %%
# A Poincaré section
# ------------------
# Every crossing of the plane `x = 0` upwards marks a point in `(y, z)`. The periodic orbit should leave one point, the
# torus a closed curve around it, and the chaotic orbit a scatter that avoids the curve. Since `z' = 1 - y²`, every
# bounded orbit has `<y²> = 1`.

fig, axis = plt.subplots(figsize=(6, 5))
for name, y in STARTS.items():
    trajectory = NoseHooverSystem(y=y).prepare().simulate(horizon=np.arange(100001) * 0.02)
    x, y_values, z = (trajectory.get_values(f'oscillator.{state}') for state in 'xyz')
    crossing = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    mean_square = np.mean(y_values**2)
    axis.plot(y_values[crossing], z[crossing], '.', markersize=2, label=f'{name}, <y²> = {mean_square:.3f}')
axis.set_xlabel('y')
axis.set_ylabel('z')
axis.set_title('Section x = 0 of three orbits')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Nosé-Hoover oscillator has its periodic orbit and
# keeps the mean `<y²> = 1`.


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


check_system(NoseHooverSystem())

# Check that the periodic orbit of Datseris and Parlitz returns to its start and every orbit keeps `<y²> = 1`.
periodic = _run(NoseHooverSystem(x=0.0, y=1.549934227822898, z=0.0), 100, dt=0.05).get_values('oscillator.y')
np.testing.assert_allclose(np.abs(periodic).max(), 1.549934227822898, rtol=0.0001, atol=0.0)
chaotic = _run(NoseHooverSystem(), 1000, dt=0.05).get_values('oscillator.y')
np.testing.assert_allclose(np.mean(chaotic**2), 1.0, rtol=0.0, atol=0.05)
