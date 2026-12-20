"""
# Ikeda delay equation

With a delayed feedback `x' = a sin x(t - tau)`, the rest point at `π` holds while the product `a tau` stays below
`π / 2`, and beyond it the state overshoots and keeps oscillating, with swings that grow with the gain.
"""

# %%
# The equation runs from `x = 2` with `a = 1` and `tau = 2`, past the Hopf bifurcation, and the system logs `x` as a
# time series, which the blueprint shows.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import sin

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class IkedaInteraction(Interaction):
    """The law of the Ikeda delay equation `x' = a sin x(t - tau)`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose value `x` the delayed feedback moves.

        a:
            The gain of the delayed feedback.

        tau:
            The delay, a positive time.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'ikeda',
        a: float = 1.0,
        tau: float = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the delayed feedback of the value as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, t = context.target.x, context.t
        self.laws_: list[BaseLaw] = [RateLaw(x, context.a * sin(x(t=t - context.tau)))]


class IkedaSystem(BaseSystem):
    """The Ikeda delay equation `x' = a sin x(t - tau)`.

    The equation is in the form of Dilão (2023, Exercise 6.4).

    The rest points `x = k π` alternate in stability for `a > 0`: those of odd `k` attract while `a tau < π / 2`, and
    lose stability to an oscillation in a Hopf bifurcation at `a tau = π / 2`. The history before the start is the
    initial value. The system has the state `ikeda.x`.

    Args:
        x:
            The initial value, also its history.

        a:
            The gain of the delayed feedback.

        tau:
            The delay.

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
        - Ikeda and Matsumoto 1987
        - Dilão 2023
    """

    _topics = ('delay', 'dde', 'hopf bifurcation', 'oscillation')

    def __init__(
        self,
        *,
        x: float = 2.0,
        a: float = 1.0,
        tau: float = 2.0,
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
        self.a = a
        self.tau = tau

    def _build_system(self) -> System:
        """Return the system of the delayed feedback."""
        return System(
            self.label,
            elements=[Element('ikeda', values={'x': self.x})],
            interactions=[IkedaInteraction('feedback', target='ikeda', a=self.a, tau=self.tau)],
        )


SYSTEM = 'ikeda'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/ikeda', name='x', axis_x=whole_run),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=5)
trajectory = IkedaSystem().prepare().simulate(horizon=np.arange(1001) * 0.1, observers=[observer])

# %%
# Bifurcation diagram
# -------------------
# At the delay `tau = 2`, the extremes of `x` over the last part of a long run should coincide at `π` up to the gain
# `a = π / 4`, and split into the two ends of an oscillation that widens as the gain grows beyond it.

gains = np.linspace(0.2, 2.0, 37)
low, high = [], []
for a in gains:
    x = IkedaSystem(a=a).prepare().simulate(horizon=np.arange(3001) * 0.1).get_values('ikeda.x')[-500:]
    low.append(x.min())
    high.append(x.max())
fig, (series, diagram) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, trajectory.get_values('ikeda.x'))
series.axhline(np.pi, color='black', linestyle=':')
series.set_xlabel('time')
series.set_ylabel('x')
series.set_title('a = 1, tau = 2')
diagram.plot(gains, low, '.', color='C0')
diagram.plot(gains, high, '.', color='C0')
diagram.axvline(np.pi / 4, color='C3', linestyle=':', label='a tau = π / 2')
diagram.set_xlabel('gain a')
diagram.set_ylabel('extremes of x')
diagram.set_title('Hopf bifurcation at tau = 2')
diagram.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the delayed Ikeda equation settles at π for a short
# delay and oscillates about it for a long one.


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


check_system(IkedaSystem())

# Check that `x' = a sin x(t - tau)` settles at π for `a tau < π / 2` and oscillates about it beyond.
settled = _run(IkedaSystem(x=2.0, a=0.5, tau=2.0), 200, dt=0.1).get_values('ikeda.x')
np.testing.assert_allclose(settled[-1], np.pi, rtol=0.0, atol=1e-06)
oscillating = _run(IkedaSystem(x=2.0, a=1.0, tau=2.0), 200, dt=0.1).get_values('ikeda.x')[-300:]
assert oscillating.min() < np.pi - 1
assert oscillating.max() > np.pi + 1
