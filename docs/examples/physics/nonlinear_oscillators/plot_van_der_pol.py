"""
# Van der Pol

The oscillator pumps energy in at small amplitude and dissipates it at large amplitude, so every start ends on the same
limit cycle: a self-sustained oscillation of amplitude close to 2 that does not depend on the initial condition.
Pushed by a periodic force, it gives up its own rhythm and locks to the drive over a whole plateau of driving
frequencies. With derivatives of a fractional order, the memory of the past shrinks the cycle.
"""

# %%
# With `μ = 3` the oscillation is a relaxation oscillation, slow drifts broken by fast jumps. The mass starts close to
# the unstable rest point, and the default blueprint shows the position and the velocity growing onto the cycle.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import fractional
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class VanDerPolElement(Element):
    """Van der Pol oscillator at the displacement `x`, with the velocity `x'`.

    `ForcedVanDerPolInteraction` moves it by `x'' = mu (1 - x^2) x' - x + A cos(omega t)`. The damping is negative for
    small amplitudes and positive for large ones, so the unforced oscillator, `A = 0`, settles on a limit cycle of
    amplitude near 2.

    Args:
        label:
            The label of the oscillator.

        x:
            The initial displacement.

        states:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = 2.0,
        states: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.x = x


class VanDerPolSystem(BaseSystem):
    """The Van der Pol oscillator `x'' = μ (1 - x²) x' - x + A cos(ω t)`, free or driven by a periodic force.

    The free oscillator, `A = 0`, settles on a limit cycle for `μ > 0`. A strong enough force entrains the limit cycle,
    so the oscillator locks to the driving frequency inside Arnold tongues, and the motion can be quasiperiodic or
    chaotic outside them. The system has the displacement `oscillator.x` and its velocity `oscillator.x'`.

    An order `alpha` below 1 gives the fractional oscillator `D^alpha x = y`,
    `D^alpha y = μ (1 - x²) y - x + A cos(ω t)`, with Caputo derivatives, whose memory shrinks the cycle toward the rest
    point as the order falls. It has the states `oscillator.x` and `oscillator.y`, and runs well to 40 at a step of 0.1.

    Args:
        x:
            The initial displacement.

        v:
            The initial velocity, or the initial derivative `y` of order `alpha` of the fractional oscillator.

        mu:
            The strength of the nonlinear damping.

        A:
            The amplitude of the force, 0 for the free oscillator.

        omega:
            The angular frequency of the force.

        order:
            The order `alpha` of the derivatives, in `(0, 1]`, 1 for the ordinary oscillator.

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
        - van der Pol 1926
        - van der Pol and van der Mark 1927
        - Podlubny 1999
        - Gros 2015
        - Trzaska 2023
    """

    _topics = (
        'limit cycle',
        'ode',
        'second order',
        'oscillation',
        'forcing',
        'synchronization',
        'fractional',
        'memory',
    )

    def __init__(
        self,
        *,
        x: float = 2.0,
        v: float = 0.0,
        mu: float = 1.0,
        A: float = 0.0,
        omega: float = 1.0,
        order: float = 1.0,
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
        self.mu = mu
        self.A = A
        self.omega = omega
        self.order = order

    def _check(self) -> None:
        """Raise an error for an order outside `(0, 1]`.

        Raises:
            ValidationError:
                The order is not in `(0, 1]`.
        """
        super()._check()
        if not 0 < self.order <= 1:
            error_msg = f'VanDerPolSystem {self.label!r}: the order must be in (0, 1], not {self.order!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the Van der Pol oscillator, of integer or fractional order."""
        if self.order == 1:
            oscillator = VanDerPolElement('oscillator', x=self.x, states={"x'": self.v})
            drive = ForcedVanDerPolInteraction('drive', target='oscillator', mu=self.mu, A=self.A, omega=self.omega)
            return System(self.label, components=[oscillator, drive])
        oscillator = Element('oscillator', states={'x': self.x, 'y': self.v})
        drive = FractionalVanDerPolInteraction(
            'drive',
            target='oscillator',
            order=float(self.order),
            mu=self.mu,
            A=self.A,
            omega=self.omega,
        )
        return System(self.label, components=[oscillator, drive])


class ForcedVanDerPolInteraction(Interaction):
    """Van der Pol dynamics `x'' = mu (1 - x²) x' - x + A cos(omega t)` of an oscillator driven by a periodic force.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator.

        mu:
            The strength of the nonlinear damping.

        A:
            The amplitude of the force.

        omega:
            The angular frequency of the force.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        A: float = 1.0,
        omega: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.A = A
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the oscillator.

        Args:
            context:
                The namespace of the oscillator, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, t = context.get_value(f'{self.target}.x'), context.get_value('time')
        damping = context.get_value('mu') * (1 - x**2) * x.diff(t)
        self.laws_ = [
            DynamicLaw(
                target=x.diff(t, 2),
                rate=damping - x + context.get_value('A') * cos(context.get_value('omega') * t),
            ),
        ]


class FractionalVanDerPolInteraction(Interaction):
    """Fractional Van der Pol dynamics `D^alpha x = y`, `D^alpha y = mu (1 - x²) y - x + A cos(omega t)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator, whose states `x` and `y` oscillate.

        order:
            The order `alpha` of the Caputo derivatives, in `(0, 1]`.

        mu:
            The strength of the nonlinear damping.

        A:
            The amplitude of the force.

        omega:
            The angular frequency of the force.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        order: Annotated[float, RealSet.open_closed(0, 1)] = 0.9,
        mu: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        A: float = 0.0,
        omega: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.order = order
        self.mu = mu
        self.A = A
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fractional derivatives of the displacement and its rate.

        Args:
            context:
                The namespace of the oscillator, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, y, t = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value('time'),
        )
        force = context.get_value('A') * cos(context.get_value('omega') * t)
        self.laws_ = [
            DynamicLaw(target=fractional(x, self.order), rate=y),
            DynamicLaw(target=fractional(y, self.order), rate=context.get_value('mu') * (1 - x**2) * y - x + force),
        ]


SYSTEM = 'van_der_pol'

system = VanDerPolSystem(x=0.1, v=0.0, mu=3.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.05, observers=[observer])

# %%
# Attraction to the limit cycle
# -----------------------------
# Orbits started inside and outside the cycle should spiral onto the same closed curve in the phase plane, whose
# largest displacement is close to 2 for every `μ`.

fig, ax = plt.subplots(figsize=(6, 4))
for x, v in [(0.1, 0.0), (4.0, 6.0), (-3.0, -8.0)]:
    run = VanDerPolSystem(x=x, v=v, mu=3.0).prepare().simulate(horizon=np.arange(1501) * 0.02)
    ax.plot(
        run.get_values('oscillator.x'),
        run.get_values("oscillator.x'"),
        linewidth=1,
        label=f'x0 = {x}',
    )
ax.set_xlabel('x')
ax.set_ylabel("x'")
ax.set_title('Three starts, one limit cycle (μ = 3)')
ax.legend()
plt.show()


# %%
# Frequency locking
# -----------------
# A periodic force of amplitude `A = 0.3` and frequency `ω` drives the oscillator with `μ = 1`. The frequency of the
# response is measured from the upward zero crossings of `x` after a transient. Inside the
# locking range, around the natural frequency of about 0.94, the ratio of the response frequency to the driving
# frequency should be exactly 1, a flat plateau, while outside it the oscillator should drift at a frequency closer to
# its own, so the ratio departs from 1 on both sides.


def response_frequency(omega):
    """Return the mean angular frequency of the response after a transient."""
    run = VanDerPolSystem(x=2.0, v=0.0, mu=1.0, A=0.3, omega=omega).prepare().simulate(horizon=np.arange(16001) * 0.025)
    times, x = np.asarray(run.times), np.ravel(run.get_values('oscillator.x'))
    late = times > 150
    crossings = times[late][1:][(x[late][:-1] < 0) & (x[late][1:] >= 0)]
    return 2 * np.pi * (len(crossings) - 1) / (crossings[-1] - crossings[0])


omegas = np.linspace(0.6, 1.4, 21)
ratios = [response_frequency(omega) / omega for omega in omegas]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(omegas, ratios, 'o-', markersize=4)
ax.axhline(1.0, color='black', linestyle='--', linewidth=1)
ax.set_xlabel('driving frequency ω')
ax.set_ylabel('response frequency / ω')
ax.set_title('Locking plateau of the forced Van der Pol oscillator')
plt.show()


# %%
# Fractional order
# ----------------
# With an order `alpha` below 1 the derivatives are Caputo derivatives, `D^alpha x = y` and
# `D^alpha y = μ (1 - x²) y - x`. The oscillation should still be self-sustained, and orbits from inside and from
# outside should wind onto one cycle. The amplitude of `x` on the cycle should be 2 for order 1 and shrink steadily as
# the order falls, since the memory of the fractional derivatives damps the motion.


def cycle_amplitude(start, order):
    """Return the largest displacement over the last 10 time units of a run of 40."""
    run = VanDerPolSystem(x=start, order=order).prepare().simulate(horizon=np.arange(401) * 0.1)
    return np.max(np.abs(run.get_values('oscillator.x')[-100:]))


orders = np.linspace(0.7, 0.95, 6)
amplitudes = {start: [cycle_amplitude(start, order) for order in orders] for start in (0.1, 3.0)}
fig, ax = plt.subplots(figsize=(6, 4))
for start, marker in ((0.1, 'o'), (3.0, 'x')):
    ax.plot(orders, amplitudes[start], marker, label=f'from x = {start}')
ax.axhline(2.0, color='black', linewidth=0.8, label='ordinary oscillator')
ax.set_xlabel('order alpha')
ax.set_ylabel('amplitude of x on the cycle')
ax.set_title('The memory shrinks the cycle')
ax.legend(fontsize=8)
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the oscillator settles on its limit cycle of amplitude
# near 2, without damping a forced oscillator follows the forcing, a strong force entrains it, and the
# fractional oscillator keeps oscillating for orders inside the unit interval only.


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


def _upward_crossings(times, values):
    """Return the interpolated times where a series crosses zero upwards."""
    times = np.asarray(times)
    index = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
    fraction = -values[index] / (values[index + 1] - values[index])
    return times[index] + fraction * (times[index + 1] - times[index])


check_system(VanDerPolSystem(x=0.1, v=0.0, mu=3.0))


def _run_van_der_pol(x, mu, A=0.0, omega=1.0):
    """Return the trajectory of one Van der Pol oscillator over a long run."""
    oscillator = VanDerPolElement('oscillator', x=x)
    damping = ForcedVanDerPolInteraction('damping', target='oscillator', mu=mu, A=A, omega=omega)
    solver = ScipyODESolver(rtol=1e-9, atol=1e-11)
    system = System(components=[oscillator, damping], solver=solver)
    return system.prepare().simulate(horizon=_horizon(100, 0.05))


cycle = _run_van_der_pol(x=0.1, mu=1.0)
assert abs(np.abs(cycle.get_values('oscillator.x')[-400:]).max() - 2.0) <= 0.02
forced = _run_van_der_pol(x=0.0, mu=0.0, A=0.5, omega=2.0)
expected = 0.5 * (np.cos(2.0 * forced.times) - np.cos(forced.times)) / (1 - 4.0)
np.testing.assert_allclose(forced.get_values('oscillator.x'), expected, atol=1e-6)
x = VanDerPolSystem().prepare().simulate(horizon=np.arange(1001) * 0.05).get_values('oscillator.x')
assert 1.9 < np.abs(x[-200:]).max() < 2.1
locked = _run(VanDerPolSystem(A=1.0, omega=1.1), 120.0, 0.05, solver=ScipyODESolver(rtol=1e-8))
crossings = _upward_crossings(locked.times, _series(locked, 'oscillator.x')[0])
assert math.isclose(np.diff(crossings[-5:]).mean(), 2 * math.pi / 1.1, rel_tol=1e-3)
late = VanDerPolSystem(order=0.95).prepare().simulate(horizon=_horizon(40, 0.1)).get_values('oscillator.x')[-150:]
assert np.max(late) > 1.0
assert np.min(late) < -1.0
late = VanDerPolSystem(x=0.1, order=0.999).prepare().simulate(horizon=_horizon(60, 0.1)).get_values('oscillator.x')
assert abs(np.max(np.abs(late[-200:])) - 2.0) <= 0.1
with expect_error(ValidationError, 'order'):
    VanDerPolSystem(order=1.5).prepare()
