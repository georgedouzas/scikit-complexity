"""
# Fractional Lorenz

With Caputo derivatives of order 0.995 for all three states, a total order of 2.985, the Lorenz flow stays chaotic: the
trajectory winds around two unstable fixed points and switches between the two wings of a butterfly-shaped attractor
at irregular times.
"""

# %%
# The system logs its three states as time series. After the run, the whole trajectory is logged once more as a line in
# three dimensions, and the blueprint puts that view of the attractor first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.signal import find_peaks

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import fractional
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class FractionalLorenzInteraction(Interaction):
    """The laws of the fractional Lorenz flow of Grigorenko and Grigorenko.

    The flow is `D^q x = sigma (y - x)`, `D^q y = x (rho - z) - y`, `D^q z = x y - beta z`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x`, `y`, and `z` the flow moves.

        order:
            The order `q` of the Caputo derivatives of all three states, in `(0, 1]`.

        sigma:
            The Prandtl number.

        rho:
            The Rayleigh number relative to its critical value.

        beta:
            The geometric factor.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'lorenz',
        order: float = 0.995,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8 / 3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.order = order
        self.sigma = sigma
        self.rho = rho
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fractional derivatives of the three coordinates as the laws.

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
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=fractional(x, self.order), rate=context.get_value('sigma') * (y - x)),
            DynamicLaw(target=fractional(y, self.order), rate=x * (context.get_value('rho') - z) - y),
            DynamicLaw(target=fractional(z, self.order), rate=x * y - context.get_value('beta') * z),
        ]


class FractionalLorenzSystem(BaseSystem):
    """The fractional Lorenz flow of Grigorenko and Grigorenko.

    The flow is chaotic for orders close enough to 1.

    Grigorenko and Grigorenko report chaos down to the total order 2.97. With Caputo derivatives from rest and the
    predictor-corrector, the flow is chaotic for the order 0.995 of every state, a total of 2.985, and settles on a
    fixed point of the two wings for 0.99 after a chaotic transient. The system has the states `lorenz.x`, `lorenz.y`,
    and `lorenz.z`.

    Args:
        x:
            The initial convection intensity.

        y:
            The initial temperature difference between rising and falling currents.

        z:
            The initial deviation of the vertical temperature profile.

        order:
            The order `q` of the Caputo derivatives of all three states, in `(0, 1]`.

        sigma:
            The Prandtl number.

        rho:
            The Rayleigh number relative to its critical value.

        beta:
            The geometric factor.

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
        - Grigorenko and Grigorenko 2003
        - Trzaska 2023
    """

    _topics = ('fractional', 'memory', 'chaos', 'strange attractor')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 1.0,
        z: float = 1.0,
        order: float = 0.995,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8 / 3,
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
        self.order = order
        self.sigma = sigma
        self.rho = rho
        self.beta = beta

    def _build_system(self) -> System:
        """Return the system of the flow."""
        return System(
            self.label,
            components=[
                Element('lorenz', values={'x': self.x, 'y': self.y, 'z': self.z}),
                FractionalLorenzInteraction(
                    'flow',
                    target='lorenz',
                    order=float(self.order),
                    sigma=self.sigma,
                    rho=self.rho,
                    beta=self.beta,
                ),
            ],
        )


SYSTEM = 'fractional_lorenz'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
camera = rrb.EyeControls3D(position=(0.0, -62.0, 26.0), look_target=(0.0, 0.0, 24.0), eye_up=(0.0, 0.0, 1.0))
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='attractor', eye_controls=camera, line_grid=False),
        rrb.TimeSeriesView(
            origin='/lorenz',
            name='x, y, z',
            axis_x=whole_run,
            defaults=[rr.SeriesLines.from_fields(widths=1.5)],
        ),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=4)
trajectory = FractionalLorenzSystem().prepare().simulate(observers=[observer], horizon=40)
points = np.column_stack([trajectory.get_values(f'lorenz.{state}') for state in 'xyz'])
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.15, colors=[255, 170, 40]), static=True)
observer.recording_.flush()

# %%
# The Lorenz map
# --------------
# As for the ordinary flow, each maximum of `z` should be almost a function of the previous one, so successive maxima
# lie on a thin tent-shaped curve. The memory of the fractional derivatives blurs the curve a little.

z = trajectory.get_values('lorenz.z')
maxima = z[find_peaks(z)[0]]
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(maxima[:-1], maxima[1:], '.', markersize=5)
ax.set_xlabel('maximum $z_n$')
ax.set_ylabel('next maximum $z_{n+1}$')
ax.set_title(f'Lorenz map of {len(maxima)} maxima of z, order 0.995')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the fractional Lorenz flow stays bounded and keeps
# switching wings.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(FractionalLorenzSystem())

# Check that the fractional Lorenz flow of order 0.995 stays bounded and keeps switching between both wings.
trajectory = FractionalLorenzSystem().prepare().simulate(horizon=_horizon(40, 0.05)).get_values('lorenz.x')
late = trajectory[-200:]
assert np.all(np.abs(trajectory) < 30)
assert np.sum(np.diff(np.sign(late)) != 0) >= 2
