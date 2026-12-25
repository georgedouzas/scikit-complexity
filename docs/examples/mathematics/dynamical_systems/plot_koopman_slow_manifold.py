"""
# Koopman slow manifold

A quadratic flow with a fast and a slow direction: every trajectory first drops quickly onto a parabola, the slow
manifold, and then slides along it to the origin. The phase plane shows trajectories from points above and below the
parabola that bend sharply onto it and run together toward the origin.
"""

# %%
# The example builds `KoopmanSlowManifoldSystem` with `mu = -0.05` and `lam = -1`, starting from `(1, -1)`. Six more
# runs from other starting points share the phase plane. After the runs, every orbit is logged once as a line in the
# phase plane together with the parabola `x2 = b x1^2`, `b = lam / (lam - 2 mu)`, in dark blue, and the blueprint puts
# this view first, as the primary view. The vertical axis of the plane points up.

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


class KoopmanSlowManifoldInteraction(Interaction):
    """The laws of the quadratic flow `x1' = mu x1`, `x2' = lam (x2 - x1^2)`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x1` and `x2` the flow moves.

        mu:
            The slow eigenvalue.

        lam:
            The fast eigenvalue.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'flow',
        mu: float = -0.05,
        lam: float = -1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.lam = lam

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x1, x2 = context.target.x1, context.target.x2
        mu, lam = context.mu, context.lam
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x1, rate=mu * x1),
            DynamicLaw(target=x2, rate=lam * (x2 - x1**2)),
        ]


class KoopmanSlowManifoldSystem(BaseSystem):
    """The quadratic flow `x1' = mu x1`, `x2' = lam (x2 - x1^2)`.

    The flow has a slow manifold and a linear embedding.

    For `lam < mu < 0` the fast direction contracts onto the slow manifold `x2 = x1^2`, and the state then slides along
    it to the origin. With the observable `x1^2`, the coordinates `(x1, x2, x1^2)` span a Koopman-invariant subspace in
    which the flow is linear, with the eigenvalues `mu`, `lam`, and `2 mu`. The Koopman eigenfunctions `phi_mu = x1` and
    `phi_lam = x2 - b x1^2` with `b = lam / (lam - 2 mu)` decay exactly as `exp(mu t)` and `exp(lam t)`, so trajectories
    follow the parabolas `x2 = b x1^2 + C |x1|^(lam / mu)`. The system has the states `flow.x1` and `flow.x2`.

    Args:
        x1:
            The initial slow coordinate.

        x2:
            The initial fast coordinate.

        mu:
            The slow eigenvalue.

        lam:
            The fast eigenvalue.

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
        - Brunton, Budišić, Kaiser, and Kutz 2022
        - Tu et al. 2014
        - Brunton et al. 2016
    """

    _topics = ('Koopman operator', 'slow manifold', 'eigenfunctions', 'ode')

    def __init__(
        self,
        *,
        x1: float = 1.0,
        x2: float = -1.0,
        mu: float = -0.05,
        lam: float = -1.0,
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
        self.x1 = x1
        self.x2 = x2
        self.mu = mu
        self.lam = lam

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('flow', values={'x1': self.x1, 'x2': self.x2})],
            interactions=[
                KoopmanSlowManifoldInteraction('koopman_slow_manifold', target='flow', mu=self.mu, lam=self.lam),
            ],
        )


SYSTEM = 'koopman_slow_manifold'
MU, LAM = -0.05, -1.0
SCALE = 100.0

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/phase_plane',
            name='phase plane',
            visual_bounds=rrb.VisualBounds2D(x_range=[-170, 170], y_range=[-170, 120]),
        ),
        rrb.TimeSeriesView(origin='/flow', name='x1, x2', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = KoopmanSlowManifoldSystem().prepare().simulate(horizon=np.arange(401) * 0.1, observers=[observer])
starts = [(-1.0, -1.0), (1.5, 0.0), (-1.5, 0.0), (0.5, 1.5), (-0.5, 1.5), (1.2, 1.5)]
orbits = [trajectory] + [
    KoopmanSlowManifoldSystem(x1=x1, x2=x2).prepare().simulate(horizon=np.arange(401) * 0.1) for x1, x2 in starts
]
b = LAM / (LAM - 2 * MU)
parabola = np.linspace(-1.6, 1.6, 101)
strips = [
    np.column_stack([SCALE * orbit.get_values('flow.x1'), -SCALE * orbit.get_values('flow.x2')]) for orbit in orbits
]
observer.recording_.log('phase_plane/orbits', rr.LineStrips2D(strips, radii=1.0, colors=[255, 170, 40]), static=True)
observer.recording_.log(
    'phase_plane/manifold',
    rr.LineStrips2D([np.column_stack([SCALE * parabola, -SCALE * b * parabola**2])], radii=1.0, colors=[60, 90, 200]),
    static=True,
)
observer.recording_.flush()

# %%
# Linear dynamics in Koopman coordinates
# --------------------------------------
# With the observable `x1^2`, the coordinates `(x1, x2, x1^2)` evolve linearly with the eigenvalues `mu`, `lam`, and
# `2 mu`. The Koopman eigenfunctions `x1` and `x2 - b x1^2` should therefore decay exactly as `exp(mu t)` and
# `exp(lam t)` along every orbit, straight lines on a logarithmic scale.

times = trajectory.times
fig, (plane, eigen) = plt.subplots(1, 2, figsize=(10, 4))
for orbit in orbits:
    plane.plot(orbit.get_values('flow.x1'), orbit.get_values('flow.x2'), color='tab:orange', linewidth=1)
plane.plot(parabola, b * parabola**2, color='tab:blue', label=f'slow manifold x2 = {b:.3f} x1^2')
plane.set_xlabel('x1')
plane.set_ylabel('x2')
plane.set_title('Fast collapse onto the slow manifold')
plane.legend()
for orbit in orbits[:3]:
    eigen.semilogy(times, np.abs(orbit.get_values('flow.x1')), color='tab:orange', linewidth=1)
    eigen.semilogy(
        times,
        np.abs(orbit.get_values('flow.x2') - b * orbit.get_values('flow.x1') ** 2),
        color='tab:green',
        linewidth=1,
    )
eigen.semilogy(times, np.exp(MU * times), 'k--', label='exp(mu t)')
eigen.semilogy(times, np.exp(LAM * times), 'k:', label='exp(lam t)')
eigen.set_ylim(1e-12, 3)
eigen.set_xlabel('time')
eigen.set_ylabel('|eigenfunction|')
eigen.set_title('Koopman eigenfunctions decay exponentially')
eigen.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and its two Koopman eigenfunctions decay exponentially at
# their rates.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(KoopmanSlowManifoldSystem())

# Check that the Koopman eigenfunctions `x1` and `x2 - b x1^2` decay as `exp(mu t)` and `exp(lam t)`.
mu, lam = -0.05, -1.0
trajectory = KoopmanSlowManifoldSystem(x1=1.0, x2=-1.0, mu=mu, lam=lam).prepare().simulate(horizon=_horizon(40, 0.1))
times = 0.1 * np.arange(len(trajectory.get_values('flow.x1')))
b = lam / (lam - 2 * mu)
fast = trajectory.get_values('flow.x2') - b * trajectory.get_values('flow.x1') ** 2
np.testing.assert_allclose(trajectory.get_values('flow.x1'), np.exp(mu * times), rtol=1e-5)
np.testing.assert_allclose(fast, (-1.0 - b) * np.exp(lam * times), atol=1e-5)
