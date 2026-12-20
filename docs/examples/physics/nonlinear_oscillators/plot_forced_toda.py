"""
# Forced Toda oscillator

A damped oscillator with an exponential spring, stiff when compressed and soft when stretched, is driven periodically.
Its response leans far to the soft side, and under a stronger drive it goes through period doublings and chaos.
"""

# %%
# The oscillator has the damping `d = 0.1` and the driving amplitude `a = 0.88`. The default blueprint shows the
# displacement and the velocity over the run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.analysis import section
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class TodaInteraction(Interaction):
    """Forced Toda dynamics `x'' = -d x' - (e^x - 1) + a sin(omega t)` of a passive asymmetric oscillator.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator.

        d:
            The damping.

        a:
            The amplitude of the forcing.

        omega:
            The angular frequency of the forcing.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        d: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        a: float = 0.88,
        omega: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.d = d
        self.a = a
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the oscillator.

        Args:
            context:
                The namespace of the oscillator, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, t = context.target.x, context.t
        rate = -context.d * x.diff(t) - (exp(x) - 1) + context.a * sin(context.omega * t)
        self.laws_ = [RateLaw(x.diff(t, 2), rate)]


class ForcedTodaSystem(BaseSystem):
    """The forced Toda oscillator `x'' + d x' + e^x - 1 = a sin(omega t)`.

    It is a passive asymmetric oscillator.

    The exponential spring is stiff for `x > 0` and soft for `x < 0`, unlike the symmetric spring of the Duffing
    oscillator. Its free frequency falls from 1 as the amplitude grows, so the resonance curve bends to low driving
    frequencies and the response swings far to the soft side. Stronger driving gives coexisting responses and period
    doubling cascades to chaos as the driving period `2π / ω` changes. The system has the displacement `toda.x` and its
    velocity `toda.x'`.

    Args:
        x:
            The initial displacement.

        v:
            The initial velocity.

        d:
            The damping.

        a:
            The amplitude of the forcing.

        omega:
            The angular frequency of the forcing.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Toda 1967
        - Kurz and Lauterborn 1988
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'second order', 'forcing', 'resonance')

    def __init__(
        self,
        *,
        x: float = 0.0,
        v: float = 0.0,
        d: float = 0.1,
        a: float = 0.88,
        omega: float = 1.0,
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
        self.d = d
        self.a = a
        self.omega = omega

    def _build_system(self) -> System:
        """Return the system of the forced Toda oscillator."""
        toda = Element('toda', values={'x': self.x, "x'": self.v})
        spring = TodaInteraction('spring', target='toda', d=self.d, a=self.a, omega=self.omega)
        return System(self.label, elements=[toda], interactions=[spring])


SYSTEM = 'forced_toda'

system = ForcedTodaSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(300.0), observers=[observer])

# %%
# Orbit diagram
# -------------
# With the stronger driving amplitude `a = 2`, the displacement is sampled once per driving period `T = 2π / ω` after
# a transient, each run starting from the final state of the previous one. A single point is a response of period `T`,
# two points a period-doubled response, and a smear of points a chaotic one.

fig, ax = plt.subplots(figsize=(6, 4))
x, v = 0.0, 0.0
for period in np.linspace(2.0, 6.0, 41):
    omega = 2 * math.pi / period
    system = ForcedTodaSystem(x=x, v=v, a=2.0, omega=omega)
    points = section(
        system,
        kind='stroboscopic',
        kind_params={'period': period, 'n_points': 30, 'n_transient': 60},
    )
    values = np.asarray(points.values['toda.x'])
    x, v = float(values[-1]), float(np.asarray(points.values["toda.x'"])[-1])
    ax.plot(np.full(values.size, period), values, ',', color='black')
ax.set_xlabel('driving period T')
ax.set_ylabel('x at multiples of T')
ax.set_title('Orbit diagram of the forced Toda oscillator, a = 2')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the free oscillator keeps its energy and swings further
# on the soft side, and the driven one oscillates about a negative mean.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(ForcedTodaSystem())
x, v = _series(_run(ForcedTodaSystem(x=0.0, v=math.sqrt(2.0), d=0.0, a=0.0), 30.0, 0.01), 'toda.x', "toda.x'")
assert np.ptp(v**2 / 2 + np.exp(x) - 1 - x) < 1e-8
assert abs(x.max() - 1.1462) <= 2e-3
assert abs(x.min() + 1.8414) <= 2e-3
x = _series(_run(ForcedTodaSystem(omega=0.8), 300.0, 0.05), 'toda.x')[0]
assert x[len(x) // 2 :].mean() < -0.05
