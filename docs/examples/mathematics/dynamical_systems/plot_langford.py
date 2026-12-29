"""
# Langford attractor

The orbit circles the `z` axis on a torus whose surface wrinkles and tears, so the motion is no longer quasiperiodic:
Langford's flow at the reference constants of Dilão is chaotic on a doughnut-shaped strange attractor.
"""

# %%
# The flow runs for 200 time units, and the system logs its three states as time series. After the run, the orbit is
# logged once more as a line in three dimensions, and the blueprint puts that view first, as the primary view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.signal import find_peaks

from shared.checks import check_system
from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class LangfordInteraction(Interaction):
    """The laws of the Langford flow, a rotation in `x, y` with the height `z`.

    Its radius and height couple into a torus that breaks into chaos. The flow is `x' = (z - b) x - d y`,
    `y' = d x + (z - b) y`, and `z' = c + a z - z³ / 3 - (x² + y²)(1 + e z) + f z x³`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose coordinates `x`, `y`, and `z` the flow moves.

        a:
            The linear growth of the height.

        b:
            The height above which the rotation grows.

        c:
            The constant drive of the height.

        d:
            The angular frequency of the rotation.

        e:
            The coupling of the radius and the height.

        f:
            The term that breaks the rotational symmetry.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'langford',
        a: float = 0.95,
        b: float = 0.7,
        c: float = 0.6,
        d: float = 3.5,
        e: float = 0.25,
        f: float = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.f = f

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the three coordinates as the laws.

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
        a, b, c, d, e, f = (
            context.get_value('a'),
            context.get_value('b'),
            context.get_value('c'),
            context.get_value('d'),
            context.get_value('e'),
            context.get_value('f'),
        )
        radius = x**2 + y**2
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=x, rate=(z - b) * x - d * y),
            DynamicLaw(target=y, rate=d * x + (z - b) * y),
            DynamicLaw(target=z, rate=c + a * z - z**3 / 3 - radius * (1 + e * z) + f * z * x**3),
        ]


class LangfordSystem(BaseSystem):
    """The Langford flow, a rotation whose torus breaks into a strange attractor.

    The torus breaks for the defaults of Dilão.

    The flow is `x' = (z - b) x - d y`, `y' = d x + (z - b) y`, and
    `z' = c + a z - z³ / 3 - (x² + y²)(1 + e z) + f z x³`, with the reference constants of Dilão (2023, Exercise
    3.22). Without `f` the flow is symmetric under rotations about the `z` axis.

    The system has the states `langford.x`, `langford.y`, and `langford.z`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial height.

        a:
            The linear growth of the height.

        b:
            The height above which the rotation grows.

        c:
            The constant drive of the height.

        d:
            The angular frequency of the rotation.

        e:
            The coupling of the radius and the height.

        f:
            The term that breaks the rotational symmetry.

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
        - Langford 1984
        - Dilão 2023
    """

    _topics = ('chaos', 'ode', 'torus', 'strange attractor')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.0,
        z: float = 0.0,
        a: float = 0.95,
        b: float = 0.7,
        c: float = 0.6,
        d: float = 3.5,
        e: float = 0.25,
        f: float = 0.1,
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
        self.c = c
        self.d = d
        self.e = e
        self.f = f

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            components=[
                Element('langford', states={'x': self.x, 'y': self.y, 'z': self.z}),
                LangfordInteraction(
                    'flow',
                    target='langford',
                    a=self.a,
                    b=self.b,
                    c=self.c,
                    d=self.d,
                    e=self.e,
                    f=self.f,
                ),
            ],
        )


SYSTEM = 'langford'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='attractor', line_grid=False),
        rrb.TimeSeriesView(origin='/langford', name='x, y, z', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=100)
trajectory = LangfordSystem().prepare().simulate(horizon=np.arange(20001) * 0.01, observers=[observer])
points = np.column_stack([trajectory.get_values(f'langford.{state}') for state in 'xyz'])[2000:]
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.004, colors=[230, 120, 60]), static=True)
observer.recording_.flush()

# %%
# Torus with and without its symmetry-breaking term
# -------------------------------------------------
# Without the term `f z x³` the flow is symmetric under rotations about the `z` axis, so the radius and the height obey
# a planar flow that settles on a cycle, and the successive maxima of `z` settle on one value. With `f = 0.1` the
# maxima scatter along a folded curve: the torus has broken.

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
for axis, f in zip(axes, (0.0, 0.1), strict=True):
    run = LangfordSystem(f=f).prepare().simulate(horizon=np.arange(60001) * 0.01)
    z = run.get_values('langford.z')[5000:]
    maxima = z[find_peaks(z)[0]]
    axis.plot(maxima[:-1], maxima[1:], '.', markersize=3)
    axis.set_xlabel('maximum $z_n$')
    axis.set_ylabel('next maximum $z_{n+1}$')
    axis.set_title(f'Return map of the maxima of z, f = {f}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Langford flow has a positive and a zero Lyapunov
# exponent.

check_system(LangfordSystem())

# Check that the Langford flow has a positive and a zero exponent at Dilão's constants.
exponents = lyapunov(LangfordSystem(), kind_params={'until': 1000}).exponents
assert exponents[0] > 0.01
assert abs(exponents[1]) < 0.01
assert exponents[2] < 0
