"""
# Sprott's mixed flow

The same three equations hold a conservative torus and a dissipative strange attractor side by side: from `(1, 0, 0)`
the orbit winds on a torus that keeps every volume, and from `(2, 0, 0)` it falls onto a chaotic attractor that
shrinks volumes.
"""

# %%
# The orbit from `(2, 0, 0)` runs for 200 time units, and the system logs its three states as time series. Both orbits
# are logged once as lines in three dimensions, and the blueprint puts that view first.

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


class MixedFlowInteraction(Interaction):
    """The laws of Sprott's flow, conservative and dissipative at once.

    The flow is `x' = y + 2xy + xz`, `y' = 1 - 2x² + yz`, `z' = x - x² - y²`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose coordinates `x`, `y`, and `z` the flow moves.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role = 'flow') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the three coordinates as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y, z = context.target.x, context.target.y, context.target.z
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x, rate=y + 2 * x * y + x * z),
            DynamicLaw(target=y, rate=1 - 2 * x**2 + y * z),
            DynamicLaw(target=z, rate=x - x**2 - y**2),
        ]


class SprottMixedFlowSystem(BaseSystem):
    """Sprott's flow with a conservative torus and a dissipative chaotic attractor.

    The torus and the attractor lie side by side.

    The flow is `x' = y + 2xy + xz`, `y' = 1 - 2x² + yz`, `z' = x - x² - y²`, whose volumes change at the rate
    `2(y + z)`. From `(1, 0, 0)` the orbit winds on a 2-torus where this rate averages to zero, and from the default
    `(2, 0, 0)` it falls onto a chaotic attractor where it averages below zero (Datseris and Parlitz 2022, Exercises
    3.17 and 8.16).

    The system has the states `flow.x`, `flow.y`, and `flow.z`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate.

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
        - Sprott 2014
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'conservative', 'strange attractor', 'torus')

    def __init__(
        self,
        *,
        x: float = 2.0,
        y: float = 0.0,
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
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('flow', values={'x': self.x, 'y': self.y, 'z': self.z})],
            interactions=[MixedFlowInteraction('mixed_flow', target='flow')],
        )


SYSTEM = 'sprott_mixed_flow'
STARTS = {'torus': (1.0, [80, 160, 240]), 'attractor': (2.0, [230, 80, 80])}

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/orbits', name='torus and attractor', line_grid=False),
        rrb.TimeSeriesView(origin='/flow', name='x, y, z', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=20)
trajectory = SprottMixedFlowSystem().prepare().simulate(horizon=np.arange(4001) * 0.05, observers=[observer])
runs = {}
for name, (x, color) in STARTS.items():
    runs[name] = SprottMixedFlowSystem(x=x).prepare().simulate(horizon=np.arange(20001) * 0.05)
    points = np.column_stack([runs[name].get_values(f'flow.{state}') for state in 'xyz'])[:4000]
    observer.recording_.log(f'orbits/{name}', rr.LineStrips3D([points], radii=0.005, colors=color), static=True)
observer.recording_.flush()

# %%
# Volume rate
# -----------
# Volumes change at the rate `2(y + z)`, the trace of the Jacobian. Its running mean along each orbit should tend to 0
# on the torus and to a negative value on the attractor (Datseris and Parlitz, Exercise 8.16).

fig, axis = plt.subplots(figsize=(7, 4))
for name, trajectory in runs.items():
    rate = 2 * (trajectory.get_values('flow.y') + trajectory.get_values('flow.z'))
    running = np.cumsum(rate) / np.arange(1, rate.size + 1)
    axis.plot(trajectory.times, running, label=f'{name}, mean {rate.mean():.3f}')
axis.axhline(0, color='black', linestyle=':')
axis.set_xlabel('time')
axis.set_ylabel('running mean of 2(y + z)')
axis.set_title('Conservative torus, dissipative attractor')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the flow conserves volume from one start and contracts
# it from another.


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


check_system(SprottMixedFlowSystem())

# Check that the mean volume rate `2(y + z)` is zero from `(1, 0, 0)` and negative from `(2, 0, 0)`.
rates = []
for x in (1.0, 2.0):
    trajectory = _run(SprottMixedFlowSystem(x=x), 1000, dt=0.05)
    rates.append(np.mean(2 * (trajectory.get_values('flow.y') + trajectory.get_values('flow.z'))[2000:]))
assert abs(rates[0]) < 0.01
assert rates[1] < -0.1
