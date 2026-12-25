"""
# Hopf normal form

Past the supercritical Hopf bifurcation, `mu > 0`, the focus at the origin repels and every orbit spirals onto a
limit cycle of radius `√(-mu / a)`, from inside and from outside alike: a stable oscillation born with zero amplitude
that grows as the square root of the distance to the bifurcation.
"""

# %%
# The run starts near the origin at `x = 0.1` with `mu = 0.25` and `a = -1`, and spirals out onto the circle of radius
# 0.5. The system logs `x` and `y` as time series. After the run, its orbit and an orbit started outside the cycle are
# logged once as lines in the phase plane, and the blueprint puts this view first, as the primary view.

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


class HopfFormInteraction(Interaction):
    """The laws of the Hopf normal form.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the flow moves.

        mu:
            The bifurcation parameter.

        omega:
            The angular frequency.

        a:
            The cubic coefficient, the sign of the first Lyapunov coefficient.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        mu: float = 0.25,
        omega: float = 1.0,
        a: float = -1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.omega = omega
        self.a = a

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        mu, omega, a = context.mu, context.omega, context.a
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x, rate=mu * x - omega * y + a * x * (x**2 + y**2)),
            DynamicLaw(target=y, rate=omega * x + mu * y + a * y * (x**2 + y**2)),
        ]


class HopfFormSystem(BaseSystem):
    """The Hopf normal form.

    Its focus gives birth to a limit cycle of radius `√(-μ / a)` as μ crosses 0.

    `x' = μx - ωy + a x (x² + y²)` and `y' = ωx + μy + a y (x² + y²)`, supercritical for `a < 0`. The system has the
    states `form.x` and `form.y`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        mu:
            The bifurcation parameter.

        omega:
            The angular frequency.

        a:
            The cubic coefficient, the sign of the first Lyapunov coefficient.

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
        - Gros 2015
        - Dilão 2023
    """

    _topics = ('bifurcation', 'normal form', 'ode', 'limit cycle')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.0,
        mu: float = 0.25,
        omega: float = 1.0,
        a: float = -1.0,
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
        self.mu = mu
        self.omega = omega
        self.a = a

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x, 'y': self.y})],
            interactions=[HopfFormInteraction('hopf_form', target='form', mu=self.mu, omega=self.omega, a=self.a)],
        )


SYSTEM = 'hopf_form'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/phase_plane',
            name='phase plane',
            visual_bounds=rrb.VisualBounds2D(x_range=[-110, 110], y_range=[-110, 110]),
        ),
        rrb.TimeSeriesView(origin='/form', name='x, y', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = HopfFormSystem(x=0.1).prepare().simulate(horizon=np.arange(501) * 0.1, observers=[observer])
outside = HopfFormSystem(x=1.0).prepare().simulate(horizon=np.arange(501) * 0.1)
strips = [
    np.column_stack([100 * run.get_values('form.x'), -100 * run.get_values('form.y')]) for run in (trajectory, outside)
]
observer.recording_.log(
    'phase_plane',
    rr.LineStrips2D(strips, radii=0.8, colors=[[255, 170, 40], [90, 170, 255]]),
    static=True,
)
observer.recording_.flush()

# %%
# Amplitude of the cycle
# ----------------------
# The amplitude reached after a long run should be 0 for `mu < 0`, where the focus is stable, and `√mu` for `mu > 0`
# with `a = -1`.

rates = np.linspace(-0.2, 0.5, 15)
amplitudes = [
    np.hypot(*HopfFormSystem(x=0.3, mu=mu).prepare().simulate(horizon=np.arange(3001) * 0.1).states[-1]) for mu in rates
]
fig, (plane, amplitude) = plt.subplots(1, 2, figsize=(10, 4.5))
for strip, label in zip(strips, ('from inside', 'from outside'), strict=True):
    plane.plot(strip[:, 0] / 100, -strip[:, 1] / 100, label=label)
plane.set_aspect('equal')
plane.set_xlabel('x')
plane.set_ylabel('y')
plane.set_title('Both orbits wind onto the cycle')
plane.legend(fontsize=8)
grid = np.linspace(0, 0.5, 100)
amplitude.plot(grid, np.sqrt(grid), color='black', label=r'$\sqrt{\mu}$')
amplitude.plot([-0.2, 0], [0, 0], color='black')
amplitude.plot(rates, amplitudes, 'o', label='simulated')
amplitude.set_xlabel(r'$\mu$')
amplitude.set_ylabel('final amplitude')
amplitude.set_title('Amplitude grows as the square root of mu')
amplitude.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Hopf form settles on its cycle of radius `sqrt(mu)`.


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


check_system(HopfFormSystem(x=0.1))

# Check the cycle of the Hopf form, of radius `sqrt(mu)`.
hopf = _run(HopfFormSystem(mu=0.25), 60, dt=0.1)
np.testing.assert_allclose(
    math.hypot(hopf.get_values('form.x')[-1], hopf.get_values('form.y')[-1]),
    0.5,
    rtol=0.0,
    atol=0.001,
)
