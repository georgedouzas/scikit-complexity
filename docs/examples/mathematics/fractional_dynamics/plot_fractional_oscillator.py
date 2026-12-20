"""
# Fractional damped oscillator

With no friction at all, `gamma = 0`, the oscillator of order 0.8 still loses its amplitude: the memory of the
fractional derivatives damps it, and the orbit spirals into the origin of the phase plane. The displacement follows
the Mittag-Leffler function `E_(2 alpha)(-omega^2 t^(2 alpha))`, the solution of the fractional oscillation equation.
"""

# %%
# The system logs `x` and `v` as time series. After the run, its orbit in the phase plane of `x` and `v` is logged once
# as a line, next to the closed orbit of order 1, and the blueprint puts this view first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import mpmath
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.components.laws.utils import fractional
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class FractionalOscillatorInteraction(Interaction):
    """The laws of the fractional damped oscillator.

    The oscillator is `D^alpha x = v`, `D^alpha v = -omega^2 x - 2 gamma v`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `v` oscillate.

        order:
            The order `alpha` of the Caputo derivatives, in `(0, 1]`.

        omega:
            The angular frequency.

        gamma:
            The damping rate.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'oscillator',
        order: float = 0.8,
        omega: float = 1.0,
        gamma: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.order = order
        self.omega = omega
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fractional derivatives of the displacement and its rate as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, v = context.target.x, context.target.v
        self.laws_: list[BaseLaw] = [
            RateLaw(fractional(x, self.order), v),
            RateLaw(fractional(v, self.order), -(context.omega**2) * x - 2 * context.gamma * v),
        ]


class FractionalOscillatorSystem(BaseSystem):
    """The fractional damped oscillator.

    The oscillator is `D^alpha x = v`, `D^alpha v = -omega^2 x - 2 gamma v`.

    With `gamma = 0` the system is the fractional oscillation equation of order `2 alpha`, whose memory damps the
    oscillations for `1/2 < alpha < 1` without any friction. Order 1 gives the harmonic oscillator. The system has the
    states `oscillator.x` and `oscillator.v`.

    Args:
        x:
            The initial displacement.

        v:
            The initial value of the first state's derivative of order `alpha`.

        order:
            The order `alpha` of the Caputo derivatives, in `(0, 1]`.

        omega:
            The angular frequency.

        gamma:
            The damping rate.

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
        - Podlubny 1999
        - Trzaska 2023
    """

    _topics = ('fractional', 'memory', 'oscillator')

    def __init__(
        self,
        *,
        x: float = 1.0,
        v: float = 0.0,
        order: float = 0.8,
        omega: float = 1.0,
        gamma: float = 0.0,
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
        self.v = v
        self.order = order
        self.omega = omega
        self.gamma = gamma

    def _build_system(self) -> System:
        """Return the system of the oscillator."""
        return System(
            self.label,
            elements=[Element('oscillator', values={'x': self.x, 'v': self.v})],
            interactions=[
                FractionalOscillatorInteraction(
                    'oscillator_law',
                    target='oscillator',
                    order=float(self.order),
                    omega=self.omega,
                    gamma=self.gamma,
                ),
            ],
        )


SYSTEM = 'fractional_oscillator'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/phase_plane',
            name='phase plane of x and v',
            visual_bounds=rrb.VisualBounds2D(x_range=[-110, 110], y_range=[-110, 110]),
        ),
        rrb.TimeSeriesView(origin='/oscillator', name='x, v', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = (
    FractionalOscillatorSystem(order=0.8).prepare().simulate(horizon=np.arange(301) * 0.1, observers=[observer])
)
harmonic = FractionalOscillatorSystem(order=1.0).prepare().simulate(horizon=np.append(np.arange(63) * 0.1, 2 * np.pi))
strips = [
    np.column_stack([100 * run.get_values('oscillator.x'), -100 * run.get_values('oscillator.v')])
    for run in (harmonic, trajectory)
]
observer.recording_.log(
    'phase_plane',
    rr.LineStrips2D(strips, radii=0.8, colors=[[90, 170, 255], [255, 170, 40]]),
    static=True,
)
observer.recording_.flush()

# %%
# Mittag-Leffler oscillation
# --------------------------
# The Laplace transform of the two equations with `v(0) = 0` gives `x(t) = x(0) E_(2 alpha)(-omega^2 t^(2 alpha))`.
# The simulated displacement of every order should lie on it, oscillating with an amplitude that decays as a power
# law for `alpha < 1` and keeping its amplitude for order 1. The Mittag-Leffler function is the power series
# `E_a(z) = sum_k z^k / Gamma(a k + 1)`, whose terms reach `exp(30)` before they cancel at `t = 30`, so it is summed
# with 60 digits.


def mittag_leffler_series(alpha: float, values: np.ndarray, terms: int = 400) -> np.ndarray:
    """Return the Mittag-Leffler function `E_alpha(z)` at every value by its power series summed with 60 digits."""
    with mpmath.workdps(60):
        coefficients = [1 / mpmath.gamma(alpha * k + 1) for k in reversed(range(terms))]
        return np.array([float(mpmath.polyval(coefficients, mpmath.mpf(z))) for z in values])


fig, ax = plt.subplots(figsize=(7, 4.5))
for order, color in ((1.0, 'tab:blue'), (0.9, 'tab:green'), (0.8, 'tab:orange'), (0.6, 'tab:red')):
    run = FractionalOscillatorSystem(order=order).prepare().simulate(horizon=np.arange(301) * 0.1)
    exact = mittag_leffler_series(2 * order, -(run.times ** (2 * order)))
    ax.plot(run.times, run.get_values('oscillator.x'), 'o', markersize=1.5, color=color, label=f'order {order}')
    ax.plot(run.times, exact, '-', linewidth=0.8, color='black')
ax.set_xlabel('time t')
ax.set_ylabel('x(t)')
ax.set_title('Simulated oscillation on E_(2 alpha)(-t^(2 alpha)) (black)')
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the fractional oscillator loses amplitude through its
# memory and is a cosine at order 1.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(FractionalOscillatorSystem(order=0.8))

# Check that the fractional oscillator of order 0.8 loses amplitude through its memory alone.
trajectory = (
    FractionalOscillatorSystem(order=0.8).prepare().simulate(horizon=_horizon(30, 0.1)).get_values('oscillator.x')
)
assert np.min(trajectory) < -0.1
assert np.max(np.abs(trajectory[-50:])) < 0.2

# Check that the undamped oscillator of order 1 follows `cos(omega t)`.
trajectory = FractionalOscillatorSystem(order=1.0, omega=2.0).prepare().simulate(horizon=_horizon(5, 0.5))
np.testing.assert_allclose(trajectory.get_values('oscillator.x'), np.cos(2.0 * trajectory.times), atol=1e-4)
