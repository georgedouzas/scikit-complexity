"""
# Keplerian dumbbell and spin-orbit coupling

Two masses joined by a rigid rod orbit a heavy primary. The gravity gradient across the rod pulls harder on the near
mass, so the spin of the dumbbell and its orbit exchange angular momentum, the simplest spin-orbit coupling of a rigid
body, like an elongated asteroid.
"""

# %%
# The dumbbell of equal masses and length `epsilon = 0.1` starts on a circular orbit with its arm in the orbital plane,
# spinning three times faster than it orbits. The default blueprint shows its coordinates over time.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, oo, sin, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics import LagrangianInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

COORDINATES = ('u', 'theta', 'v', 'phi', 'psi')
KEPLERIAN_DUMBBELL_SOLVER = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


class DumbbellElement(Element):
    """Rigid dumbbell orbiting a primary.

    The element holds the position of its centre of mass and the orientation of its arm.

    The cylindrical coordinates `(u, theta, v)` place the centre of mass of the dumbbell relative to the primary, and
    the spherical angles `(phi, psi)` give the direction of its arm, of length `epsilon` in units of the mean orbit
    radius. The mass `1 - delta` of the dumbbell sits at `delta epsilon` along the arm and the mass `delta` at
    `1 - delta` against it. The five coordinates are those `DumbbellMotionInteraction` moves, and their velocities are
    the derivatives `u'`, `theta'`, `v'`, `phi'`, and `psi'`.

    Args:
        label:
            The label of the dumbbell.

        u:
            The initial distance from the axis through the primary.

        theta:
            The initial orbital angle.

        v:
            The initial height above the orbital plane.

        phi:
            The initial azimuth of the arm.

        psi:
            The initial polar angle of the arm, `pi / 2` in the orbital plane.

        values:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        u: float = 1.0,
        theta: float = 0.0,
        v: float = 0.0,
        phi: float = 0.0,
        psi: float = math.pi / 2,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.u = u
        self.theta = theta
        self.v = v
        self.phi = phi
        self.psi = psi


def _get_dumbbell_rates(d: SimpleNamespace) -> SimpleNamespace:
    """Return the velocities of the coordinates of a dumbbell, the values named with a prime."""
    return SimpleNamespace(**{name: getattr(d, name).diff(d.t) for name in COORDINATES})


def _get_dumbbell(s: SimpleNamespace) -> SimpleNamespace:
    """Return the coordinates of the dumbbell of a system, the time, and the parameters of its motion."""
    return SimpleNamespace(
        **vars(s.dumbbell),
        t=s.t,
        delta=s.motion.delta,
        epsilon=s.motion.epsilon,
        mu=s.motion.mu,
    )


def _get_dumbbell_energy(s: SimpleNamespace) -> Expression:
    """Return the energy of the dumbbell of a system, the sum of its kinetic and potential energies."""
    d = _get_dumbbell(s)
    kinetic, potential = _get_dumbbell_parts(d, _get_dumbbell_rates(d))
    return kinetic + potential


def _get_dumbbell_momentum(s: SimpleNamespace) -> Expression:
    """Return the angular momentum of the dumbbell of a system about the normal of the orbital plane."""
    d = _get_dumbbell(s)
    rates = _get_dumbbell_rates(d)
    inertia = d.delta * (1 - d.delta) / d.mu * d.epsilon**2
    return d.u**2 * rates.theta + inertia * sin(d.psi) ** 2 * rates.phi


def _get_dumbbell_distances(d: SimpleNamespace) -> tuple[Expression, Expression]:
    """Return the distances `rho12`, `rho13` from the primary to both dumbbell masses."""
    radius = d.u**2 + d.v**2
    projection = d.u * sin(d.psi) * cos(d.theta - d.phi) + d.v * cos(d.psi)
    first = radius + d.delta**2 * d.epsilon**2 + 2 * d.delta * d.epsilon * projection
    second = radius + (1 - d.delta) ** 2 * d.epsilon**2 - 2 * (1 - d.delta) * d.epsilon * projection
    return sqrt(first), sqrt(second)


def _get_dumbbell_parts(d: SimpleNamespace, rates: SimpleNamespace) -> tuple[Expression, Expression]:
    """Return the kinetic and potential energies of a dumbbell per reduced orbit mass.

    The energies follow from given rates.
    """
    inertia = d.delta * (1 - d.delta) / d.mu * d.epsilon**2
    orbit = rates.u**2 + d.u**2 * rates.theta**2 + rates.v**2
    spin = inertia * (rates.psi**2 + sin(d.psi) ** 2 * rates.phi**2)
    first, second = _get_dumbbell_distances(d)
    return (orbit + spin) / 2, -(1 - d.delta) / first - d.delta / second


class DumbbellMotionInteraction(LagrangianInteraction):
    """Motion of a rigid dumbbell around a primary.

    The motion is the Euler-Lagrange equations of the Lagrangian of its orbit and its spin.

    The Lagrangian is `L = (u'² + u² theta'² + v'²) / 2 + I (psi'² + sin² psi phi'²) / 2 + (1 - delta) / rho12 + delta /
    rho13`, with the moment of inertia `I = delta (1 - delta) epsilon² / mu` of the arm and the distances `rho12` and
    `rho13` of the two masses from the primary.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the dumbbell.

        delta:
            The share of the second mass in the mass of the dumbbell, `1 / 2` for equal masses.

        epsilon:
            The length of the arm in units of the mean orbit radius.

        mu:
            The share of the primary in the mass of the three bodies.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        delta: Annotated[float, RealSet.open(0, 1)] = 0.5,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        mu: Annotated[float, RealSet.open(0, 1)] = 0.9,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.delta = delta
        self.epsilon = epsilon
        self.mu = mu

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the coordinates `(u, theta, v, phi, psi)` of the dumbbell."""
        return [getattr(context.target, name) for name in COORDINATES]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian of the orbit and the spin of the dumbbell.

        Args:
            context:
                The namespace of the dumbbell, the time `t`, and the parameters.

            positions:
                The symbols of the coordinates.

            velocities:
                The symbols of the velocities.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        d = SimpleNamespace(
            **dict(zip(COORDINATES, positions, strict=True)),
            delta=context.delta,
            epsilon=context.epsilon,
            mu=context.mu,
        )
        rates = SimpleNamespace(**dict(zip(COORDINATES, velocities, strict=True)))
        kinetic, potential = _get_dumbbell_parts(d, rates)
        return kinetic - potential


class KeplerianDumbbellSystem(BaseSystem):
    """The Keplerian dumbbell.

    Two masses on a rigid massless arm orbit a primary under gravity.

    The centre of mass of the dumbbell at the cylindrical coordinates `(u, theta, v)` about the primary and the arm at
    the spherical angles `(phi, psi)` move under the dimensionless Lagrangian `L = (u'² + u² theta'² + v'²) / 2 + I
    (psi'² + sin² psi phi'²) / 2 + (1 - delta) / rho12 + delta / rho13`, with the moment of inertia `I = delta (1 -
    delta) epsilon² / mu` of the arm. The distances of the two masses from the primary are `rho12² = u² + v² + delta²
    epsilon² + 2 delta epsilon P` and `rho13² = u² + v² + (1 - delta)² epsilon² - 2 (1 - delta) epsilon P`, with `P = u
    sin psi cos(theta - phi) + v cos psi`. Its Euler-Lagrange equations are the equations of motion of Dilão and
    Murteira. The gravity gradient across the arm couples the spin to the orbit, the simplest spin-orbit coupling of a
    rigid body. For `epsilon = 0` the orbit is a Kepler orbit, of period `2π` at `u = 1`. The energy and the angular
    momentum about the normal to the orbital plane are conserved. By default the arm spins three times faster than it
    orbits, in the orbital plane, and its spin and orbit exchange angular momentum. The system has the coordinates
    `dumbbell.u`, `dumbbell.theta`, `dumbbell.v`, `dumbbell.phi`, and `dumbbell.psi`, their velocities named with a
    prime, and the observables `dumbbell.energy` and `dumbbell.angular_momentum`.

    Args:
        u:
            The initial distance of the centre of mass from the axis through the primary.

        vu:
            The initial radial velocity.

        theta:
            The initial orbital angle.

        omega:
            The initial orbital angular velocity.

        phi:
            The initial azimuth of the arm.

        spin:
            The initial spin of the arm about the normal to the orbital plane.

        v:
            The initial height above the orbital plane.

        vv:
            The initial vertical velocity.

        psi:
            The initial polar angle of the arm, `pi / 2` in the orbital plane.

        vpsi:
            The initial rate of the polar angle of the arm.

        delta:
            The share of the second mass in the mass of the dumbbell, `1 / 2` for equal masses.

        epsilon:
            The length of the arm in units of the mean orbit radius.

        mu:
            The share of the primary in the mass of the three bodies.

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
        - Dilão and Murteira 2020
        - Dilão 2023
    """

    _topics = ('mechanics', 'ode', 'second order', 'gravity', 'spin-orbit coupling', 'lagrangian')

    def __init__(
        self,
        *,
        u: float = 1.0,
        vu: float = 0.0,
        theta: float = 0.0,
        omega: float = 1.0,
        phi: float = 0.0,
        spin: float = 3.0,
        v: float = 0.0,
        vv: float = 0.0,
        psi: float = 1.5707963267948966,
        vpsi: float = 0.0,
        delta: float = 0.5,
        epsilon: float = 0.1,
        mu: float = 0.9,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('dumbbell.energy', _get_dumbbell_energy),
            Observable('dumbbell.angular_momentum', _get_dumbbell_momentum),
        ),
        invariants: Mapping[str, float] | None = {'dumbbell.energy': 1e-06, 'dumbbell.angular_momentum': 1e-06},
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = KEPLERIAN_DUMBBELL_SOLVER,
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
        self.u = u
        self.vu = vu
        self.theta = theta
        self.omega = omega
        self.phi = phi
        self.spin = spin
        self.v = v
        self.vv = vv
        self.psi = psi
        self.vpsi = vpsi
        self.delta = delta
        self.epsilon = epsilon
        self.mu = mu

    def _build_system(self) -> System:
        """Return the system of two masses on a rigid arm that orbit a primary."""
        dumbbell = DumbbellElement(
            'dumbbell',
            u=self.u,
            theta=self.theta,
            v=self.v,
            phi=self.phi,
            psi=self.psi,
            values={"u'": self.vu, "theta'": self.omega, "v'": self.vv, "phi'": self.spin, "psi'": self.vpsi},
        )
        motion = DumbbellMotionInteraction(
            'motion',
            target='dumbbell',
            delta=self.delta,
            epsilon=self.epsilon,
            mu=self.mu,
        )
        return System(self.label, elements=[dumbbell], interactions=[motion])


SYSTEM = 'keplerian_dumbbell'

system = KeplerianDumbbellSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
simulation = system.prepare().simulate(horizon=np.arange(1201) * 0.05, observers=[observer])

# %%
# Exchange of angular momentum
# ----------------------------
# The orbital angular momentum `u² theta'` and the spin `I phi'` should oscillate in opposite phase, while their sum,
# the total angular momentum, stays constant to the accuracy of the solver.

run = KeplerianDumbbellSystem(epsilon=0.3, spin=1.5).prepare().simulate(horizon=np.arange(1201) * 0.05)
trajectory = run
times = np.asarray(trajectory.times)
u, theta_rate, phi_rate = (np.ravel(trajectory.get_values(f'dumbbell.{name}')) for name in ('u', "theta'", "phi'"))
inertia = 0.25 / 0.9 * 0.3**2
orbit, spin = u**2 * theta_rate, inertia * phi_rate
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(times, orbit - orbit[0], label='orbital')
ax.plot(times, spin - spin[0], label='spin')
ax.plot(times, orbit + spin - orbit[0] - spin[0], '--', color='black', label='total')
ax.set_xlabel('time')
ax.set_ylabel('change of angular momentum')
ax.set_title('Spin-orbit exchange, epsilon = 0.3')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the dumbbell keeps its energy and its angular momentum, and a
# very short dumbbell follows a Kepler orbit.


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


check_system(KeplerianDumbbellSystem())
default = KeplerianDumbbellSystem().prepare().simulate(horizon=30.0)
energy, momentum = _series(default, 'dumbbell.energy', 'dumbbell.angular_momentum')
assert math.isclose(momentum[0], 1 + 0.25 / 0.9 * 0.01 * 3, rel_tol=1e-6)
assert np.ptp(energy) < 1e-8
assert np.ptp(momentum) < 1e-8
assert np.abs(_series(default, 'dumbbell.v')[0]).max() < 1e-12
short = _run(KeplerianDumbbellSystem(epsilon=1e-3, spin=1.0), 2 * math.pi, 0.01)
u, theta = _series(short, 'dumbbell.u', 'dumbbell.theta')
assert np.ptp(u) < 1e-5
assert math.isclose(theta[-1], 2 * math.pi, rel_tol=1e-5)
