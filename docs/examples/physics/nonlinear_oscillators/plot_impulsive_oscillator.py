"""
# Strongly nonlinear oscillator under periodic impulses

An oscillator with a very stiff spring, `x'' + tan(x) / cos²(x)`, is kicked by impulses of alternating sign. For the
right amplitude every impulse reverses the motion, and the oscillator repeats with exactly the period of the kicks.
"""

# %%
# The defaults start the exact periodic orbit of amplitude `A = 1.2` for the impulse amplitude `H = 2`, whose quarter
# period is `a = q arccos(H q² / sqrt((1 - q²) (1 - q² H²)))` with `q = cos A`. The default blueprint shows the
# displacement and the velocity, which jumps at every impulse.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, oo, tan
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, EventLaw, RateLaw
from skcomplex.components.laws.utils import periodic_guard
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParameterError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

SPRINGS = ('tangent', 'linear')


IMPULSIVE_OSCILLATOR_SOLVER = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


class KickInteraction(Interaction):
    """Periodic kicks that change the velocity of an oscillator by a fixed amount.

    Physics names them kicks, instantaneous changes of momentum at `start + j * period` for `j` from 0. Every kick adds
    `kick` to the velocity `x'` of the state `x` of the target. A kick at the initial time of a run does not fire.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the oscillator whose velocity the kicks change.

        state:
            The name of the state whose velocity the kicks change.

        kick:
            The change of the velocity at every kick.

        period:
            The period of the kicks.

        start:
            The time of the first kick.
    """

    _law_classes = (EventLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        kick: float = 1.0,
        period: float = 1.0,
        start: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.kick = kick
        self.period = period
        self.start = start

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the event that kicks the velocity whenever the periodic guard crosses zero.

        Args:
            context:
                The namespace of the oscillator, the time `t`, and the parameters.
        """
        super()._prepare(context)
        velocity = getattr(context.target, self.state).diff(context.t)
        guard = periodic_guard(context.t, self.period, self.start)
        self.laws_ = [DynamicLaw(events={self.label: {'when': guard, 'reset': {velocity: velocity + context.kick}}})]


class ImpulsiveOscillatorElement(Element):
    """Displacement of an oscillator that rings freely between periodic impulses.

    The impulses kick its velocity.

    A spring interaction gives the restoring force, and kick interactions change the velocity `x'` at their times.

    Args:
        label:
            The label of the oscillator.

        x:
            The initial displacement.

        values:
            Further values by name, such as the initial velocity `x'`, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.0,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.x = x


class ImpulsiveSpringInteraction(Interaction):
    """Restoring force of an impulsive oscillator, the stiff tangent spring or a linear one.

    The tangent spring gives `x'' = -tan(x) / cos²(x)` and the linear spring `x'' = -omega0² x`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator.

        spring:
            The restoring force, `'tangent'` for `tan(x) / cos²(x)` or `'linear'` for `omega0² x`.

        omega0:
            The natural frequency of the linear spring.

    Raises:
        ParameterError:
            The spring is unknown.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        spring: str = 'tangent',
        omega0: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.spring = spring
        self.omega0 = omega0

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ParameterError:
                The spring is unknown.
        """
        super()._check()
        if self.spring not in SPRINGS:
            error_msg = f'The spring of {self._get_owner()} is {self.spring!r}. Use one of {", ".join(SPRINGS)}.'
            raise ParameterError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the oscillator.

        Args:
            context:
                The namespace of the oscillator, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x = context.target.x
        rate = -tan(x) / cos(x) ** 2 if self.spring == 'tangent' else -(context.omega0**2) * x
        self.laws_ = [DynamicLaw(target=x.diff(context.t, 2), rate=rate)]


class ImpulsiveOscillatorSystem(BaseSystem):
    """An oscillator kicked by a periodic train of impulses of alternating sign.

    The stiff spring gives `x'' + tan(x) / cos²(x) = 2 H Σ_k (-1)^k δ(t - (2 k - 1) a)`, a strongly nonlinear
    oscillator whose free motion `sin x = sin A sin(t / cos A)` of amplitude `A < π / 2` is known exactly. Between the
    impulses the oscillator rings freely, and every impulse is an event that kicks its velocity, by `-2 H` at the times
    `(4 k + 1) a` and by `2 H` at the times `(4 k + 3) a`. A motion of amplitude `A` is periodic with the period `4 a`
    of the impulses when an impulse reverses its velocity, which gives
    `a = q arccos(H q² / sqrt((1 - q²) (1 - q² H²)))` with `q = cos A`, for `arctan H < A < π / 2`. The defaults start
    the orbit of amplitude `A = 1.2` for `H = 2`, from `x = 0` with the speed `tan A`.

    The temporal dipole shift `gamma` in `(-1, 1)` replaces the rectangular wave whose derivative gives the impulses
    with the derivative of an asymmetric saw-tooth wave: the negative impulses move to `(4 k + 1 - gamma) a`, the
    positive ones to `(4 k + 3 + gamma) a`, and both grow to `2 H / (1 - gamma²)`. The linear spring gives the harmonic
    oscillator `x'' + omega0² x` under the same impulses. The system has the displacement `oscillator.x` and its
    velocity `oscillator.x'`, kicked by the impulses `pull` and `push`.

    Args:
        x:
            The initial displacement.

        v:
            The initial velocity.

        H:
            The amplitude of the impulses.

        a:
            A quarter of the period of the impulses.

        gamma:
            The temporal dipole shift of the impulses, in `(-1, 1)`.

        spring:
            The restoring force, `'tangent'` for `tan(x) / cos²(x)` or `'linear'` for `omega0² x`.

        omega0:
            The natural frequency of the linear spring.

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

    Raises:
        ParameterError:
            The spring is unknown, the quarter period is not positive, or the shift is outside `(-1, 1)`.

    References:
        - Pilipchuk 2010
        - Trzaska 2023
    """

    _topics = ('ode', 'second order', 'impulses', 'events', 'forcing')

    def __init__(
        self,
        *,
        x: float = 0.0,
        v: float = 2.572,
        H: float = 2.0,
        a: float = 0.4165,
        gamma: float = 0.0,
        spring: str = 'tangent',
        omega0: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = IMPULSIVE_OSCILLATOR_SOLVER,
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
        self.H = H
        self.a = a
        self.gamma = gamma
        self.spring = spring
        self.omega0 = omega0

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ParameterError:
                The spring is unknown, the quarter period is not positive, or the shift is outside `(-1, 1)`.
        """
        super()._check()
        if self.spring not in SPRINGS:
            error_msg = f'The spring of {self._get_owner()} is {self.spring!r}. Use one of {", ".join(SPRINGS)}.'
            raise ParameterError(error_msg)
        if not self.a > 0 or not -1 < self.gamma < 1:
            error_msg = (
                f'The a and gamma of {self._get_owner()} are {self.a!r} and {self.gamma!r}. The impulses need a '
                'positive quarter period and a shift in (-1, 1).'
            )
            raise ParameterError(error_msg)

    def _build_system(self) -> System:
        """Return the system of an oscillator kicked by a periodic train of impulses of alternating sign."""
        kick = 2 / (1 - self.gamma**2) * self.H
        oscillator = ImpulsiveOscillatorElement('oscillator', x=self.x, values={"x'": self.v})
        restoring = ImpulsiveSpringInteraction('spring', target='oscillator', spring=self.spring, omega0=self.omega0)
        pull = KickInteraction(
            'pull',
            target='oscillator',
            kick=-kick,
            period=4 * self.a,
            start=(1 - self.gamma) * self.a,
        )
        push = KickInteraction(
            'push',
            target='oscillator',
            kick=kick,
            period=4 * self.a,
            start=(3 + self.gamma) * self.a,
        )
        return System(
            self.label,
            elements=[oscillator],
            interactions=[restoring, pull, push],
        )


SYSTEM = 'impulsive_oscillator'

system = ImpulsiveOscillatorSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(251) * 0.04, observers=[observer])

# %%
# Temporal dipole shift
# ---------------------
# Shifting the impulses towards each other by `gamma` turns the rectangular wave of the kicks into the derivative of
# an asymmetric saw-tooth. The symmetric orbit should then lose its symmetry, with longer excursions on one side.

fig, ax = plt.subplots(figsize=(6, 4))
for gamma in (0.0, 0.2, 0.4):
    run = ImpulsiveOscillatorSystem(gamma=gamma).prepare().simulate(horizon=np.arange(1001) * 0.005)
    times = np.asarray(run.times)
    ax.plot(times, np.ravel(run.get_values('oscillator.x')), label=f'gamma = {gamma}')
ax.set_xlabel('time')
ax.set_ylabel('x')
ax.set_title('Impulsive oscillator with a dipole shift')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the default kicked orbit repeats with the period `4 a`
# at the exact amplitude, and the shift moves and scales the dipole impulses.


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


check_system(ImpulsiveOscillatorSystem())
amplitude, a = 1.2, 0.4165
q = math.cos(amplitude)
kicked = _run(ImpulsiveOscillatorSystem(), 3 * 4 * a, 0.001)
x, v = _series(kicked, 'oscillator.x', "oscillator.x'")
times = np.asarray(kicked.times)
assert abs(x.max() - math.asin(math.sin(amplitude) * math.sin(a / q))) <= 3e-3
for period in (1, 2, 3):
    index = np.argmin(np.abs(times - 4 * a * period))
    assert abs(x[index]) <= 0.03
    assert abs(v[index] - math.tan(amplitude)) <= 0.01
shifted = _run(ImpulsiveOscillatorSystem(a=0.5, gamma=0.5, spring='linear'), 1.8, 0.01)
pull, push = shifted.events[:2]
assert (pull.label, push.label) == ('pull', 'push')
assert math.isclose(pull.time, 0.25, rel_tol=1e-6)
assert math.isclose(push.time, 1.75, rel_tol=1e-6)
assert math.isclose(pull.after[1] - pull.before[1], -4 / 0.75, rel_tol=1e-6)
assert math.isclose(push.after[1] - push.before[1], 4 / 0.75, rel_tol=1e-6)
