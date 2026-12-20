"""
# Fractional relaxation

A state whose Caputo derivative of order `alpha` relaxes it, `D^alpha x = -x`, decays as the Mittag-Leffler function
`E_alpha(-t^alpha)`: faster than the exponential at first, then far slower, as the power law `t^(-alpha)`. The lower
the order, the longer the memory of the start and the heavier the tail.
"""

# %%
# The system runs with order 0.6 and logs `x` as a time series. Runs of orders 1, 0.8, 0.6, and 0.4 from the same state
# are logged once as curves of `x` against time, and the blueprint puts that view first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system, expect_error
from skcomplex.core.analysis import symbolic
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.components.laws.utils import fractional
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, FractionalSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class FractionalRelaxationInteraction(Interaction):
    """The law of fractional relaxation `D^alpha x = -lam x`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose state `x` relaxes.

        order:
            The order `alpha` of the Caputo derivative, in `(0, 1]`.

        lam:
            The relaxation rate.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'relaxation',
        order: float = 0.6,
        lam: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.order = order
        self.lam = lam

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fractional derivative of the state as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        self.laws_: list[BaseLaw] = [RateLaw(fractional(x, self.order), -context.lam * x)]


class FractionalRelaxationSystem(BaseSystem):
    """Fractional relaxation `D^alpha x = -lambda x`.

    The relaxation decays as the Mittag-Leffler function `E_alpha`.

    The solution `x(0) E_alpha(-lambda t^alpha)` decays slower than any exponential, as the power law `t^(-alpha)` at
    long times, since the Caputo derivative keeps the memory of the whole past. Order 1 gives exponential decay. The
    system has the state `relaxation.x`.

    Args:
        x:
            The initial value.

        order:
            The order `alpha` of the Caputo derivative, in `(0, 1]`.

        lam:
            The relaxation rate.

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

    _topics = ('fractional', 'memory', 'anomalous relaxation')

    def __init__(
        self,
        *,
        x: float = 1.0,
        order: float = 0.6,
        lam: float = 1.0,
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
        self.order = order
        self.lam = lam

    def _build_system(self) -> System:
        """Return the system of the relaxation."""
        return System(
            self.label,
            elements=[Element('relaxation', values={'x': self.x})],
            interactions=[
                FractionalRelaxationInteraction(
                    'relaxation_law',
                    target='relaxation',
                    order=float(self.order),
                    lam=self.lam,
                ),
            ],
        )


SYSTEM = 'fractional_relaxation'
ORDERS = (1.0, 0.8, 0.6, 0.4)
COLORS = [[90, 170, 255], [120, 210, 120], [255, 170, 40], [235, 90, 90]]

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/orders',
            name='x(t) for orders 1, 0.8, 0.6, 0.4',
            visual_bounds=rrb.VisualBounds2D(x_range=[-10, 210], y_range=[-105, 5]),
        ),
        rrb.TimeSeriesView(origin='/relaxation', name='x, order 0.6', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    FractionalRelaxationSystem(order=0.6).prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])
)
runs = {
    order: FractionalRelaxationSystem(order=order).prepare().simulate(horizon=np.arange(201) * 0.1) for order in ORDERS
}
strips = [np.column_stack([10 * run.times, -100 * run.get_values('relaxation.x')]) for run in runs.values()]
observer.recording_.log('orders', rr.LineStrips2D(strips, radii=0.8, colors=COLORS), static=True)
observer.recording_.flush()

# %%
# Mittag-Leffler decay
# --------------------
# The symbolic analysis solves the relaxation of every order exactly, as the Mittag-Leffler function
# `E_alpha(-lambda t^alpha)` evaluated at `lambda = 1`. Every simulated curve should lie on it, and at long times on
# the power law `t^(-alpha) / Gamma(1 - alpha)`, a straight line on logarithmic axes, while order 1 drops as `exp(-t)`.

fig, ax = plt.subplots(figsize=(6, 4.5))
for (order, run), color in zip(runs.items(), COLORS, strict=True):
    times = run.times[1:]
    solve = symbolic(FractionalRelaxationSystem(order=order), kind='solve', kind_params={'use_initial_state': True})
    solution = solve.solutions['relaxation.x'].rhs()
    symbols = {str(symbol): symbol for symbol in solution.variables()}
    exact = [float(solution.subs({symbols['t']: time, symbols['lam_relaxation_law']: 1.0})) for time in times]
    ax.loglog(
        times,
        run.get_values('relaxation.x')[1:],
        'o',
        markersize=2,
        color=np.array(color) / 255,
        label=f'order {order}',
    )
    ax.loglog(times, exact, '-', linewidth=0.8, color='black')
    if order < 1:
        ax.loglog(times[50:], times[50:] ** -order / math.gamma(1 - order), ':', color=np.array(color) / 255)
ax.set_ylim(1e-4, 1.5)
ax.set_xlabel('time t')
ax.set_ylabel('x(t)')
ax.set_title('Simulated relaxation on E_alpha(-t^alpha) (black)')
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and fractional relaxation decays more slowly than the
# exponential, runs on the Caputo solver, and follows a new order.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(FractionalRelaxationSystem(order=0.6))

# Check that relaxation of order 0.5 stays above the exponential decay of order 1 at long times.
exponential = (
    FractionalRelaxationSystem(order=1).prepare().simulate(horizon=_horizon(20, 0.1)).get_values('relaxation.x')
)
memory = FractionalRelaxationSystem(order=0.5).prepare().simulate(horizon=_horizon(20, 0.1)).get_values('relaxation.x')
assert np.all(memory[50:] > exponential[50:])
np.testing.assert_allclose(exponential[50], np.exp(-5.0), rtol=0.0001, atol=0.0)
assert memory[-1] > 0.1

# Check that order 1 prepares ordinary equations and a fractional order the Caputo solver.
ordinary = FractionalRelaxationSystem(order=1).prepare()
memory = FractionalRelaxationSystem(order=0.5).prepare()
assert ordinary.form_ == 'ordinary differential equations'
assert memory.form_ == 'fractional differential equations'
assert isinstance(memory.solver_, FractionalSolver)

# Check that an order above 1 is rejected when the system prepares.
with expect_error(ValidationError, r'number in \(0, 1\]'):
    FractionalRelaxationSystem(order=1.5).prepare()

# Check that a new order reaches the run after the system prepares again.
system = FractionalRelaxationSystem(order=0.5).prepare()
before = system.simulate(horizon=np.arange(6.0)).get_values('relaxation.x')[-1]
after = system.set_params(order=0.9).prepare().simulate(horizon=np.arange(6.0)).get_values('relaxation.x')[-1]
assert after < before

# Check that relaxation of order 1 decays as `exp(-lam t)`.
trajectory = FractionalRelaxationSystem(x=2.0, order=1.0, lam=0.5).prepare().simulate(horizon=np.arange(5.0))
np.testing.assert_allclose(trajectory.get_values('relaxation.x'), 2.0 * np.exp(-0.5 * trajectory.times), rtol=1e-4)
