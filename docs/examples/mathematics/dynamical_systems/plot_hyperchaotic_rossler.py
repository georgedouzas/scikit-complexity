"""
# Hyperchaotic Rössler flow

Rössler's four-dimensional flow stretches its attractor in two directions at once: two Lyapunov exponents are positive,
so nearby orbits separate along a surface rather than a line, the first example of hyperchaos.
"""

# %%
# The flow runs for 300 time units, and the system logs its four states as time series. After the run, the orbit is
# logged once more as a line in the space of `x`, `y`, and `w`, and the blueprint puts that view first.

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


class HyperchaoticRosslerInteraction(Interaction):
    """The laws of rössler's four-dimensional flow.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x`, `y`, `z`, and `w` the flow moves.

        a:
            The feedback of the second coordinate on itself.

        b:
            The constant drive of the third coordinate.

        c:
            The growth of the fourth coordinate.

        d:
            The damping of the fourth coordinate by the third.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'rossler',
        a: float = 0.25,
        b: float = 3.0,
        c: float = 0.05,
        d: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y, z, w = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
            context.get_value(f'{self.target}.w'),
        )
        a, b, c, d = context.get_value('a'), context.get_value('b'), context.get_value('c'), context.get_value('d')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=x, rate=-(y + z)),
            DynamicLaw(target=y, rate=x + a * y + w),
            DynamicLaw(target=z, rate=b + x * z),
            DynamicLaw(target=w, rate=c * w - d * z),
        ]


class HyperchaoticRosslerSystem(BaseSystem):
    """Rössler's four-dimensional flow.

    The flow is hyperchaotic with two positive Lyapunov exponents for its defaults.

    The flow `x' = -(y + z)`, `y' = x + a y + w`, `z' = b + x z`, `w' = c w - d z` stretches the attractor in two
    directions at once, with the exponents near 0.11 and 0.02 for the constants of Dilão (2023, Exercise 4.18). The
    system has the states `rossler.x`, `rossler.y`, `rossler.z`, and `rossler.w`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate.

        w:
            The initial fourth coordinate.

        a:
            The feedback of the second coordinate on itself.

        b:
            The constant drive of the third coordinate.

        c:
            The growth of the fourth coordinate.

        d:
            The damping of the fourth coordinate by the third.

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
        - Dilão 2023
    """

    _topics = ('chaos', 'ode', 'hyperchaos', 'strange attractor')

    def __init__(
        self,
        *,
        x: float = -10.0,
        y: float = -6.0,
        z: float = 0.0,
        w: float = 10.0,
        a: float = 0.25,
        b: float = 3.0,
        c: float = 0.05,
        d: float = 0.5,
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
        self.w = w
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            components=[
                Element('rossler', states={'x': self.x, 'y': self.y, 'z': self.z, 'w': self.w}),
                HyperchaoticRosslerInteraction(
                    'hyperchaotic_rossler',
                    target='rossler',
                    a=self.a,
                    b=self.b,
                    c=self.c,
                    d=self.d,
                ),
            ],
        )


SYSTEM = 'hyperchaotic_rossler'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='x, y, w', line_grid=False),
        rrb.TimeSeriesView(origin='/rossler', name='x, y, z, w', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=25)
trajectory = HyperchaoticRosslerSystem().prepare().simulate(horizon=np.arange(6001) * 0.05, observers=[observer])
points = np.column_stack([trajectory.get_values(f'rossler.{state}') for state in 'xyw'])[400:]
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.05, colors=[200, 90, 200]), static=True)
observer.recording_.flush()

# %%
# Lyapunov spectrum
# -----------------
# Averaged over longer and longer times, the four exponents should settle near 0.11 and 0.02, two positive values, then
# a zero exponent along the flow and a strongly negative one.

times = np.array([250, 500, 1000, 2000, 4000])
spectra = np.array(
    [lyapunov(HyperchaoticRosslerSystem(), kind_params={'until': until}).exponents[:3] for until in times],
)
fig, (orbit, spectrum) = plt.subplots(1, 2, figsize=(10, 4))
orbit.plot(points[:, 0], points[:, 2], linewidth=0.3)
orbit.set_xlabel('x')
orbit.set_ylabel('w')
orbit.set_title('Projection of the attractor')
for index in range(3):
    spectrum.semilogx(times, spectra[:, index], 'o-', label=f'exponent {index + 1}')
spectrum.axhline(0, color='black', linestyle=':')
spectrum.set_xlabel('averaging time')
spectrum.set_ylabel('Lyapunov exponent')
spectrum.set_title('Two positive exponents')
spectrum.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the four-dimensional Rössler flow has two positive
# Lyapunov exponents.

check_system(HyperchaoticRosslerSystem())

# Check that the four-dimensional Rössler flow is hyperchaotic, with exponents near 0.11 and 0.02.
exponents = lyapunov(HyperchaoticRosslerSystem(), kind_params={'until': 2000}).exponents
np.testing.assert_allclose(exponents[0], 0.11, rtol=0.0, atol=0.02)
np.testing.assert_allclose(exponents[1], 0.02, rtol=0.0, atol=0.01)
assert exponents[3] < 0
