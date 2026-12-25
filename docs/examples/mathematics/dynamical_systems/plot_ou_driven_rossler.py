"""
# Ornstein-Uhlenbeck driven Rössler

The control parameter `eta` of a Rössler flow wanders slowly as an Ornstein-Uhlenbeck process, a random walk pulled back
to its mean. As the control drifts, the flow passes through different regimes of its bifurcation diagram, so the
trajectory does not settle on one attractor but smears a band of loops of varying size. The view shows this smeared band
in three dimensions, with the spikes of `z` that lift the trajectory out of the plane.
"""

# %%
# The example builds `OUDrivenRosslerSystem` with the parameters `a = 0.2`, `b = 0.4`, and `c = 5.743` of Cestnik
# and Martens, the correlation time `tau = 50`, and the noise amplitude `rho = 1.5`, so the control has the standard
# deviation `rho / sqrt(2 tau) = 0.15`. After the run of 600 time units, the trajectory is logged once as a line in
# three dimensions, and the blueprint puts that view first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.signal import find_peaks

from shared.checks import check_system
from shared.mathematics.flows import RosslerInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, NoiseLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

OU_DRIVEN_ROSSLER_SOLVER = SDESolver(dt=0.01)


class OUDriveInteraction(Interaction):
    """The drive of a flow by a control `eta` that follows an Ornstein-Uhlenbeck process.

    The control adds to the rate of `y` and follows `eta' = (-eta + rho xi) / tau` with white noise `xi`, so it relaxes
    to 0 over the correlation time `tau`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose coordinate `y` the control drives and that holds the control `eta`.

        tau:
            The correlation time of the control.

        rho:
            The amplitude of the noise of the control.
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(self, label: str, *, target: Role = 'rossler', tau: float = 50.0, rho: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.tau = tau
        self.rho = rho

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive of `y` and the rate and noise of the control as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        y, eta = context.target.y, context.target.eta
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=y, rate=eta),
            DynamicLaw(target=eta, rate=-eta / context.tau),
            DynamicLaw(target=eta, noise=context.rho / context.tau),
        ]


class OUDrivenRosslerSystem(BaseSystem):
    """The Rössler flow driven through its bifurcations.

    A slow Ornstein-Uhlenbeck control parameter drives the flow.

    The flow is `x' = -y - z`, `y' = x + a y + eta`, `z' = b + z (x - c)`, Eq. 13 of Cestnik and Martens, and the
    control follows `eta' = (-eta + rho xi) / tau` with white noise `xi`. The control is an Ornstein-Uhlenbeck process
    with the correlation time `tau` and the stationary variance `rho^2 / (2 tau)`. A control that varies slowly against
    the period of the flow sweeps it through the period doublings and chaotic bands of its bifurcation diagram. The
    system has the states `rossler.x`, `rossler.y`, `rossler.z`, and the control `rossler.eta`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate.

        a:
            The feedback of the second coordinate on itself.

        b:
            The constant drive of the third coordinate.

        c:
            The threshold of the third coordinate's growth.

        tau:
            The correlation time of the control.

        rho:
            The amplitude of the noise of the control.

        eta:
            The initial control.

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
            The solver of the problem, by default the one tuned for the system, or `'auto'` for the one the system
            chooses.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Cestnik and Martens 2025
        - Rössler 1976
        - Uhlenbeck and Ornstein 1930
    """

    _topics = ('Rössler', 'Ornstein-Uhlenbeck', 'sde', 'bifurcation diagram', 'chaos', 'nonstationary')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 1.0,
        z: float = 1.0,
        a: float = 0.2,
        b: float = 0.4,
        c: float = 5.743,
        tau: float = 50.0,
        rho: float = 0.5,
        eta: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = OU_DRIVEN_ROSSLER_SOLVER,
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
        self.tau = tau
        self.rho = rho
        self.eta = eta

    def _build_system(self) -> System:
        """Return the system of the flow and its drive."""
        return System(
            self.label,
            elements=[Element('rossler', values={'x': self.x, 'y': self.y, 'z': self.z, 'eta': self.eta})],
            interactions=[
                RosslerInteraction('flow', target='rossler', a=self.a, b=self.b, c=self.c),
                OUDriveInteraction('control', target='rossler', tau=self.tau, rho=self.rho),
            ],
        )


SYSTEM = 'ou_driven_rossler'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
camera = rrb.EyeControls3D(position=(0.0, -40.0, 18.0), look_target=(1.0, 0.0, 6.0), eye_up=(0.0, 0.0, 1.0))
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='attractor', eye_controls=camera, line_grid=False),
        rrb.TimeSeriesView(origin='/rossler', name='x, y, z, eta', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=25)
trajectory = (
    OUDrivenRosslerSystem(rho=1.5, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(6001) * 0.1)
)
points = np.column_stack([trajectory.get_values(f'rossler.{state}') for state in 'xyz'])[500:]
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.05, colors=[255, 170, 40]), static=True)
observer.recording_.flush()

# %%
# A bifurcation diagram from one noisy run
# ----------------------------------------
# Every local maximum of `x`, plotted against the control at that moment, samples the bifurcation diagram of the flow
# at that control. Over a long run, the maxima of the noisy flow should fall near the maxima of the flow held at fixed
# controls, the diagram that Cestnik and Martens reconstruct from such data. The control should be Gaussian with the
# standard deviation 0.15.

long = OUDrivenRosslerSystem(rho=1.5, random_state=1).prepare().simulate(horizon=np.arange(30001) * 0.1)
x, eta = long.get_values('rossler.x'), long.get_values('rossler.eta')
peaks = find_peaks(x)[0]
fig, (diagram, density) = plt.subplots(1, 2, figsize=(10, 4))
diagram.plot(eta[peaks], x[peaks], '.', markersize=3, alpha=0.5, label='noisy control')
for control in np.linspace(-0.3, 0.3, 13):
    fixed = OUDrivenRosslerSystem(eta=control, tau=1e9, rho=0.0)
    held = fixed.prepare().simulate(horizon=np.arange(8001) * 0.1).get_values('rossler.x')[3000:]
    maxima = held[find_peaks(held)[0]]
    diagram.plot(np.full(maxima.size, control), maxima, 'k.', markersize=3)
diagram.plot([], [], 'k.', label='fixed control')
diagram.set_xlabel('control eta')
diagram.set_ylabel('local maxima of x')
diagram.set_title('Maxima trace the bifurcation diagram')
diagram.legend()
density.hist(eta, bins=60, density=True, alpha=0.6)
grid = np.linspace(-0.6, 0.6, 200)
density.plot(grid, np.exp(-(grid**2) / (2 * 0.15**2)) / np.sqrt(2 * np.pi * 0.15**2), 'k--', label='N(0, 0.15^2)')
density.set_xlabel('control eta')
density.set_ylabel('density')
density.set_title('The control is an Ornstein-Uhlenbeck process')
density.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the control is an Ornstein-Uhlenbeck process of its
# stationary variance and the flow stays bounded.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(OUDrivenRosslerSystem(rho=1.5, random_state=0))

# Check that the control is an Ornstein-Uhlenbeck process of stationary variance. The variance is rho^2 / (2 tau),
# and the flow stays bounded.
trajectory = OUDrivenRosslerSystem(tau=1.0, rho=0.2, random_state=0).prepare().simulate(horizon=_horizon(800, 0.1))
np.testing.assert_allclose(trajectory.get_values('rossler.eta').var(), 0.2**2 / 2, rtol=0.1, atol=0.0)
assert np.abs(trajectory.get_values('rossler.x')).max() < 20
