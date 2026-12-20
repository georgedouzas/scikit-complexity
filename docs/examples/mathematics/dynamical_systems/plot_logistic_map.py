"""
# Logistic map

As the growth rate `r` rises from 2.8 to 4, the long-run value of `x` splits into 2, 4, 8, ... branches at ever closer
values of `r`, and past `r ≈ 3.57` it fills whole bands: the period-doubling route to chaos, with windows of order
such as the period-3 window near `r = 3.83`.
"""

# %%
# The map runs at the chaotic rate `r = 3.7`, and the system logs `x` as a time series. The orbit diagram, the values
# that `x` visits after a transient of 500 steps at 400 values of `r`, is logged once as points, and the blueprint puts
# it first, as the primary view. The dotted path `logistic.r` sets the rate of every run on one prepared copy of the
# system, so the map is compiled once for all 400 rates.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from skcomplex.core.analysis import lyapunov
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.experiments import orbit_diagram
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role


class LogisticMapInteraction(Interaction):
    """The law of the logistic map `x' = r x (1 - x)`.

    The growth rate `r` holds one value per member, so a group of maps can give every member a rate of its own, and
    `replicate` gives every replica of one map its own rate as `logistic.r`.

    Args:
        label:
            The label of the interaction.

        target:
            The element or group whose state `x` the map moves.

        r:
            The growth rate, one value or one value per member of the target.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
        r: Annotated[npt.ArrayLike, PerMember('target')] = 3.7,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of the state as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, r = context.target.x, context.r
        self.laws_: list[BaseLaw] = [UpdateLaw(x, r * x * (1 - x))]


class LogisticMapSystem(BaseSystem):
    """The logistic map `x_{t+1} = r x_t (1 - x_t)`.

    The map reaches chaos through period doubling as `r` grows.

    The system has the state `map.x` and the parameter `logistic.r`. An array of initial values gives an ensemble of
    maps iterated together, with one entry of `map.x` per map.

    Args:
        x:
            The initial value, between 0 and 1, or a one-dimensional array of initial values, one per map.

        r:
            The growth rate, between 0 and 4.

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
        - May 1976
        - Satz 2022
    """

    _topics = ('chaos', 'discrete map', 'period doubling')

    def __init__(
        self,
        *,
        x: npt.ArrayLike = 0.2,
        r: float = 3.7,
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
        self.r = r

    def _build_system(self) -> System:
        """Return the system of the map and its law."""
        size = None if np.ndim(self.x) == 0 else len(np.asarray(self.x))
        return System(
            self.label,
            elements=[Element('map', values={'x': self.x}, n_members=size)],
            interactions=[LogisticMapInteraction('logistic', target='map', r=self.r)],
        )


SYSTEM = 'logistic_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/orbit_diagram',
            name='orbit diagram',
            visual_bounds=rrb.VisualBounds2D(x_range=[275, 405], y_range=[-102, 2]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x at r = 3.7', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = LogisticMapSystem(r=3.7).prepare().simulate(horizon=np.arange(201), observers=[observer])
rates = np.linspace(2.8, 4.0, 400)
diagram = orbit_diagram(LogisticMapSystem(), 'logistic.r', rates, 'map.x', transient=500, keep=100)
points = np.array(
    [(100 * r, -100 * x) for r, values in zip(rates, diagram.points, strict=True) for x in values],
)
observer.recording_.log('orbit_diagram', rr.Points2D(points, radii=0.12, colors=[90, 170, 255]), static=True)
observer.recording_.flush()

# %%
# Lyapunov exponent along the cascade
# -----------------------------------
# The largest Lyapunov exponent should touch 0 at every period doubling, stay negative on the periodic branches and in
# the periodic windows, and turn positive where the orbit diagram fills bands, reaching `ln 2` at `r = 4`.

sample = np.linspace(2.8, 4.0, 41)
exponents = [
    lyapunov(
        LogisticMapSystem(r=3.7),
        kind_params={'until': 1000, 'parameters': {'logistic.r': r}},
    ).exponents[0]
    for r in sample
]
fig, (orbits, exponent_axes) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
orbits.plot(points[:, 0] / 100, -points[:, 1] / 100, ',', color='C0')
orbits.set_ylabel('long-run x')
orbits.set_title('Orbit diagram and Lyapunov exponent of the logistic map')
exponent_axes.plot(sample, exponents, '.-', color='C3')
exponent_axes.axhline(0, color='black', linewidth=0.8)
exponent_axes.axhline(np.log(2), color='black', linestyle=':', label='ln 2')
exponent_axes.set_ylim(-1.5, 1)
exponent_axes.set_xlabel('growth rate r')
exponent_axes.set_ylabel('Lyapunov exponent')
exponent_axes.legend(loc='lower left')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and an ensemble of logistic maps follows the orbit of each
# map run alone.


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


check_system(LogisticMapSystem(r=3.7))

# Check that five maps at `r = 2` all settle on the fixed point 1/2, with one state per map.
trajectory = _run(LogisticMapSystem(x=np.linspace(0.01, 0.99, 5), r=2.0), 50)
values = trajectory.get_values('map.x')
assert values.shape == (51, 5)
np.testing.assert_allclose(values[-1], np.full(5, 0.5), rtol=0.0, atol=1e-06)

# Check that every member of an ensemble follows the orbit of the map started alone at its value.
ensemble = _run(LogisticMapSystem(x=[0.2, 0.3], r=3.7), 20).get_values('map.x')
single = _run(LogisticMapSystem(x=0.3, r=3.7), 20).get_values('map.x')
assert single.shape == (21,)
np.testing.assert_allclose(ensemble[:, 1], single, rtol=1e-06, atol=1e-12)
