"""
# Lorenz

The trajectory never settles and never repeats: it winds around two unstable fixed points and switches between the two
wings of the butterfly-shaped Lorenz attractor at irregular times.
"""

# %%
# The system logs its three states as time series. After the run, the whole trajectory is logged once more as a line in
# three dimensions, and the blueprint puts that view of the attractor first, as the primary view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.signal import find_peaks

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class LorenzElement(Element):
    """An element with the three states of the Lorenz flow.

    `LorenzInteraction` gives the flow `x' = sigma (y - x)`, `y' = x (rho - z) - y`, `z' = x y - beta z`.

    Args:
        label:
            The label of the element.

        x:
            The initial convection intensity.

        y:
            The initial temperature difference between rising and falling currents.

        z:
            The initial deviation of the vertical temperature profile.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = 1.0,
        y: float = 1.0,
        z: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z


class LorenzInteraction(Interaction):
    """The Lorenz flow of the three states of the element it binds.

    The flow is `x' = sigma (y - x)`, `y' = x (rho - z) - y`, `z' = x y - beta z`.
    For `sigma = 10`, `rho = 28`, and `beta = 8/3` its runs never settle and never repeat, the strange attractor of
    Lorenz. Lorenz derived it from convection in the atmosphere, it models a laser and a water wheel, and it drives a
    response system in studies of chaotic synchronization.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element with the states `x`, `y`, and `z`.

        sigma:
            The Prandtl number.

        rho:
            The Rayleigh number relative to its critical value.

        beta:
            The geometric factor.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'lorenz',
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8 / 3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.sigma = sigma
        self.rho = rho
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the three modes as the laws.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=s.x, rate=context.sigma * (s.y - s.x)),
            DynamicLaw(target=s.y, rate=s.x * (context.rho - s.z) - s.y),
            DynamicLaw(target=s.z, rate=s.x * s.y - context.beta * s.z),
        ]


class LorenzSystem(BaseSystem):
    """The Lorenz-63 system of convection.

    The system is chaotic on a butterfly-shaped attractor for its standard parameters.

    The system has the states `lorenz.x`, `lorenz.y`, and `lorenz.z`.

    Args:
        x:
            The initial convection intensity.

        y:
            The initial temperature difference between rising and falling currents.

        z:
            The initial deviation of the vertical temperature profile.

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
        - Lorenz 1963
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'strange attractor')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 1.0,
        z: float = 1.0,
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
        self.sigma = sigma
        self.rho = rho
        self.beta = beta

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        lorenz = LorenzElement('lorenz', x=self.x, y=self.y, z=self.z)
        flow = LorenzInteraction('flow', sigma=self.sigma, rho=self.rho, beta=self.beta)
        return System(self.label, elements=[lorenz], interactions=[flow])


SYSTEM = 'lorenz'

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
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=20)
trajectory = LorenzSystem().prepare().simulate(horizon=np.arange(5001) * 0.01, observers=[observer])
points = np.column_stack([trajectory.get_values(f'lorenz.{state}') for state in 'xyz'])
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.15, colors=[255, 170, 40]), static=True)
observer.recording_.flush()

# %%
# The Lorenz map
# --------------
# Lorenz showed that each maximum of `z` is almost a function of the previous one. Plotting successive maxima of the
# simulated `z` against each other should give a thin tent-shaped curve, the signature of chaos on the attractor.

z = trajectory.get_values('lorenz.z')
maxima = z[find_peaks(z)[0]]
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(maxima[:-1], maxima[1:], '.', markersize=4)
ax.set_xlabel('maximum $z_n$')
ax.set_ylabel('next maximum $z_{n+1}$')
ax.set_title(f'Lorenz map of {len(maxima)} maxima of z')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Lorenz flow stays on its two-lobed attractor and
# settles on its equilibria below the chaotic range.

check_system(LorenzSystem())

# Check that the Lorenz system stays bounded for 50 time units and visits both lobes of its attractor.
trajectory = LorenzSystem().prepare().simulate(horizon=np.arange(5001) * 0.01)
x, z = trajectory.get_values('lorenz.x'), trajectory.get_values('lorenz.z')
assert np.abs(x).max() < 30
assert z.max() < 60
late = x[len(x) // 5 :]
assert (late > 5).any()
assert (late < -5).any()

# Check that the Lorenz flow with `rho < 1` decays to the origin.
system = System(elements=[LorenzElement('lorenz')], interactions=[LorenzInteraction('flow', rho=0.5)])
trajectory = system.prepare().simulate(horizon=np.arange(31.0))
final = [trajectory.get_values(f'lorenz.{name}')[-1] for name in 'xyz']
np.testing.assert_allclose(final, 0.0, atol=1e-3)

# Check that the Lorenz flow with `1 < rho < 24.74` settles on `x = y = sqrt(beta (rho - 1))`, `z = rho - 1`.
system = System(elements=[LorenzElement('lorenz')], interactions=[LorenzInteraction('flow', rho=10.0)])
trajectory = system.prepare().simulate(horizon=np.arange(61.0))
beta = 8 / 3
np.testing.assert_allclose(trajectory.get_values('lorenz.x')[-1], np.sqrt(beta * 9.0), rtol=1e-3)
np.testing.assert_allclose(trajectory.get_values('lorenz.z')[-1], 9.0, rtol=1e-3)
