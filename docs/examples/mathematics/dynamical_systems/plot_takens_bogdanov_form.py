"""
# Takens-Bogdanov normal form

Near the Takens-Bogdanov point three bifurcations meet. At `beta2 = -1`, lowering `beta1` through 0 turns the stable
focus into a small limit cycle in a Hopf bifurcation. The cycle grows, slows down, and near `beta1 = -0.21` it
touches the saddle and disappears in a homoclinic bifurcation, after which orbits escape.
"""

# %%
# The run starts next to the focus at `beta1 = -0.1`, where the focus repels and the orbit spirals out onto the
# limit cycle. The system logs `x` and `y` as time series. After the run, its orbit is logged once as a line in the
# phase plane together with the separatrix of the saddle, and the blueprint puts this view first, as the primary view.

import math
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


class TakensBogdanovFormInteraction(Interaction):
    """The laws of the Takens-Bogdanov normal form `x' = y`, `y' = β1 + β2 x + x² + s x y`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the flow moves.

        beta1:
            The first unfolding parameter.

        beta2:
            The second unfolding parameter.

        sign:
            The sign `s` of the mixed term, `-1` or `1`.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        beta1: float = 0.1,
        beta2: float = -1.0,
        sign: float = -1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta1 = beta1
        self.beta2 = beta2
        self.sign = sign

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        beta1, beta2, sign = context.beta1, context.beta2, context.sign
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x, rate=y),
            DynamicLaw(target=y, rate=beta1 + beta2 * x + x**2 + sign * x * y),
        ]


class TakensBogdanovFormSystem(BaseSystem):
    """The Takens-Bogdanov normal form `x' = y`, `y' = β1 + β2 x + x² + s x y`.

    In this form a saddle-node meets a Hopf.

    The system has the states `form.x` and `form.y`.

    Args:
        x:
            The initial position.

        y:
            The initial velocity.

        beta1:
            The first unfolding parameter.

        beta2:
            The second unfolding parameter.

        sign:
            The sign `s` of the mixed term, `-1` or `1`.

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

    _topics = ('bifurcation', 'normal form', 'ode', 'codimension two')

    def __init__(
        self,
        *,
        x: float = 0.2,
        y: float = 0.0,
        beta1: float = 0.1,
        beta2: float = -1.0,
        sign: float = -1.0,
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
        self.beta1 = beta1
        self.beta2 = beta2
        self.sign = sign

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x, 'y': self.y})],
            interactions=[
                TakensBogdanovFormInteraction(
                    'takens_bogdanov_form',
                    target='form',
                    beta1=self.beta1,
                    beta2=self.beta2,
                    sign=self.sign,
                ),
            ],
        )


SYSTEM = 'takens_bogdanov_form'


def focus(beta1, beta2=-1.0):
    """Return the position of the equilibrium of the smaller root, the focus."""
    return (-beta2 - np.sqrt(beta2**2 - 4 * beta1)) / 2


# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/phase_plane',
            name='phase plane',
            visual_bounds=rrb.VisualBounds2D(x_range=[-100, 125], y_range=[-85, 85]),
        ),
        rrb.TimeSeriesView(origin='/form', name='x, y', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = TakensBogdanovFormSystem(x=focus(-0.1) + 0.02, y=0.0, beta1=-0.1)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=8)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(2001) * 0.1)
saddle = (1 + np.sqrt(1 + 0.4)) / 2
outside = TakensBogdanovFormSystem(x=saddle - 0.01, y=0.0, beta1=-0.1).prepare().simulate(horizon=60)
strips = [
    np.column_stack([100 * run.get_values('form.x'), -100 * run.get_values('form.y')]) for run in (trajectory, outside)
]
observer.recording_.log(
    'phase_plane',
    rr.LineStrips2D(strips, radii=0.6, colors=[[255, 170, 40], [90, 170, 255]]),
    static=True,
)
observer.recording_.log(
    'phase_plane/saddle',
    rr.Points2D([[100 * saddle, 0]], radii=2.5, colors=[230, 60, 60]),
    static=True,
)
observer.recording_.flush()

# %%
# From Hopf to homoclinic
# -----------------------
# Between the Hopf bifurcation at `beta1 = 0` and the homoclinic one, found here between -0.21 and -0.215 (the
# small-parameter estimate `-6 beta2² / 25` gives -0.24), the amplitude of the cycle
# should grow from 0 and its period should grow from `2π / √(-beta2) = 2π` without bound, logarithmically, as the
# cycle approaches the saddle and spends ever longer near it.

values = -np.linspace(0.005, 0.21, 21)
amplitudes, periods = [], []
for beta1 in values:
    run = (
        TakensBogdanovFormSystem(x=focus(beta1) + 0.02, y=0.0, beta1=beta1)
        .prepare()
        .simulate(horizon=np.arange(12001) * 0.05)
    )
    x = run.get_values('form.x')[len(run.times) // 2 :]
    peaks = find_peaks(x)[0]
    amplitudes.append((x.max() - x.min()) / 2)
    periods.append(np.mean(np.diff(run.times[peaks])))
fig, (plane, growth) = plt.subplots(1, 2, figsize=(11, 4))
plane.plot(strips[0][:, 0] / 100, -strips[0][:, 1] / 100, label='limit cycle at beta1 = -0.1')
plane.plot(strips[1][:, 0] / 100, -strips[1][:, 1] / 100, label='orbit from near the saddle')
plane.plot(saddle, 0, 'o', color='C3', label='saddle')
plane.set_xlim(-0.9, 1.2)
plane.set_ylim(-0.75, 0.75)
plane.set_xlabel('x')
plane.set_ylabel('y')
plane.set_title('Limit cycle inside the separatrix')
plane.legend(fontsize=8)
growth.plot(values, amplitudes, 'o-', label='amplitude of x')
growth.set_xlabel(r'$\beta_1$')
growth.set_ylabel('amplitude')
growth.axvline(-0.2125, color="black", linestyle=":", label="homoclinic")
twin = growth.twinx()
twin.plot(values, periods, 's-', color='C1', label='period')
twin.set_ylabel('period')
growth.set_title('The cycle grows and slows towards the saddle')
growth.legend(loc='upper center', fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Takens-Bogdanov form settles on its stable focus.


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


check_system(TakensBogdanovFormSystem(x=focus(-0.1) + 0.02, y=0.0, beta1=-0.1))

# Check the stable focus of the Takens-Bogdanov form.
stable_focus = (1 - math.sqrt(0.6)) / 2
np.testing.assert_allclose(
    _run(TakensBogdanovFormSystem(), 200, dt=0.5).get_values('form.x')[-1],
    stable_focus,
    rtol=0.0,
    atol=0.001,
)
