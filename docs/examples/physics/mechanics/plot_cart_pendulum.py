"""
# Cart pendulum

A pendulum hanging from a cart that rolls freely on a track: as the bob swings one way the cart rolls the other, so
their common centre of mass never moves, and the pair swings faster than a pendulum on a fixed pivot.
"""

# %%
# Cart and bob have equal masses, the rod has length 1, and the bob starts at 0.5 radians at rest. The default
# blueprint draws the cart, the rod, and the bob, which swing in opposition.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.mechanics import LagrangianInteraction
from skcomplex import systems
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import Element
from skcomplex.types import Observable, Period, Role


def _get_cart_and_bob(y: float, theta: float, l: float, **_: float) -> np.ndarray:
    """Return the positions of a cart on a horizontal track and of its hanging bob."""
    return np.array([[y, 0.0], [y + l * np.sin(theta), -l * np.cos(theta)]])


class CartPendulumElement(Element):
    """Cart on a horizontal track at the position `y`.

    A pendulum of angle `theta` hangs from the cart.

    The position `y` and the angle `theta` are the coordinates of `CartPendulumInteraction`, their velocities are `y'`
    and `theta'`, and the masses and the length are constants of the interaction.

    Args:
        label:
            The label of the cart and pendulum.

        y:
            The initial position of the cart.

        theta:
            The initial angle of the pendulum.
    """

    _visual = ('bodies', {'positions': _get_cart_and_bob, 'rods': True, 'traced': [1]})

    def __init__(
        self,
        label: str,
        *,
        y: float = 0.0,
        theta: Annotated[float, Period(2 * math.pi)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.y = y
        self.theta = theta


class CartPendulumInteraction(LagrangianInteraction):
    """Motion of a cart and the pendulum that hangs from it.

    The motion is the Euler-Lagrange equations with a force on the cart.

    The Lagrangian is `(m1 + m2) y'² / 2 + m2 l y' θ' cos θ + m2 l² θ'² / 2 + m2 g l cos θ`, and the force `F` drives
    the position `y` of the cart.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cart and pendulum.

        g:
            The gravitational acceleration.

        F:
            A constant horizontal force on the cart.

        m1:
            The mass of the cart.

        m2:
            The mass of the bob.

        l:
            The length of the rod.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        g: Annotated[float, RealSet.open(0, oo)] = 9.81,
        F: float = 0.0,
        m1: Annotated[float, RealSet.open(0, oo)] = 1.0,
        m2: Annotated[float, RealSet.open(0, oo)] = 1.0,
        l: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g
        self.F = F
        self.m1 = m1
        self.m2 = m2
        self.l = l

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the position of the cart and the angle of the pendulum."""
        return [context.get_value(f'{self.target}.y'), context.get_value(f'{self.target}.theta')]

    def _get_forces(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> list[Expression]:
        """Return the generalized forces, the force `F` on the cart and none on the angle."""
        return [context.get_value('F'), 0]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian of the cart and pendulum.

        Args:
            context:
                The namespace of the cart, the time `t`, and the force.

            positions:
                The symbols of the position and the angle.

            velocities:
                The symbols of the velocity and the angular velocity.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        m1, m2, l, g = (context.get_value(name) for name in ('m1', 'm2', 'l', 'g'))
        theta = positions[1]
        v, w = velocities
        kinetic = (m1 + m2) * v**2 / 2 + m2 * l * v * w * cos(theta) + m2 * l**2 * w**2 / 2
        return kinetic + m2 * g * l * cos(theta)


class CartPendulumSystem(systems.BaseSystem):
    """A pendulum hanging from a cart.

    The cart slides without friction along a horizontal track.

    The Lagrange equations `(m1 + m2) y'' + m2 l (θ'' cos θ - θ'² sin θ) = F` and `l θ'' + y'' cos θ + g sin θ = 0`
    couple the position `y` of the cart and the angle `θ` of the pendulum. Without a force the horizontal momentum is
    conserved, so the cart swings against the pendulum. The system has the cart position `cart.y` and the angle
    `cart.theta`, and their velocities `cart.y'` and `cart.theta'`.

    Args:
        theta:
            The initial angle of the pendulum.

        y:
            The initial position of the cart.

        m1:
            The mass of the cart.

        m2:
            The mass of the bob.

        l:
            The length of the rod.

        g:
            The gravitational acceleration.

        F:
            A constant horizontal force on the cart.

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
        - Ryzhov et al. 2021
    """

    _topics = ('mechanics', 'ode', 'second order', 'lagrangian', 'momentum')

    def __init__(
        self,
        *,
        theta: float = 0.5,
        y: float = 0.0,
        m1: float = 1.0,
        m2: float = 1.0,
        l: float = 1.0,
        g: float = 9.81,
        F: float = 0.0,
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
        self.theta = theta
        self.y = y
        self.m1 = m1
        self.m2 = m2
        self.l = l
        self.g = g
        self.F = F

    def _build_system(self) -> systems.System:
        """Return the system of a pendulum hanging from a cart that slides along a horizontal track."""
        cart = CartPendulumElement('cart', y=self.y, theta=self.theta)
        motion = CartPendulumInteraction('motion', target='cart', F=self.F, g=self.g, m1=self.m1, m2=self.m2, l=self.l)
        return systems.System(self.label, components=[cart, motion])


SYSTEM = 'cart_pendulum'


system = CartPendulumSystem(theta=0.5, y=0.0, m1=1.0, m2=1.0, l=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(501) * 0.02, observers=[observer])

# %%
# Fixed centre of mass and a faster swing
# ---------------------------------------
# No horizontal force acts on the pair, so the centre of mass `(m1 y + m2 (y + l sin θ)) / (m1 + m2)` should stay at
# its initial value. For small swings the angle oscillates at `sqrt(g (m1 + m2) / (m1 l))`, `sqrt(2)` times faster than
# on a fixed pivot, so the measured frequency of runs with a lighter and lighter cart should follow that curve.

times = np.asarray(trajectory.times)
cart = np.ravel(trajectory.get_values('cart.y'))
bob = cart + np.sin(np.ravel(trajectory.get_values('cart.theta')))
ratios = np.linspace(0.25, 4.0, 10)
frequencies = []
for ratio in ratios:
    run = CartPendulumSystem(theta=0.05, m1=ratio, m2=1.0, l=1.0).prepare().simulate(horizon=np.arange(2001) * 0.01)
    velocity, steps = np.ravel(run.get_values("cart.theta'")), np.asarray(run.times)
    crossings = steps[1:][(velocity[:-1] < 0) & (velocity[1:] >= 0)]
    frequencies.append(2 * np.pi / np.diff(crossings).mean())
grid = np.linspace(0.2, 4.0, 200)
fig, (centre, swing) = plt.subplots(1, 2, figsize=(10, 4))
centre.plot(times, cart, label='cart')
centre.plot(times, bob, label='bob')
centre.plot(times, (cart + bob) / 2, color='black', label='centre of mass')
centre.set_xlabel('time')
centre.set_ylabel('horizontal position')
centre.set_title('The centre of mass stays put')
centre.set_ylim(-0.1, 0.7)
centre.legend(loc='upper center', ncol=3)
swing.plot(grid, np.sqrt(9.81 * (grid + 1) / grid), color='black', label='sqrt(g (m1 + m2) / (m1 l))')
swing.plot(ratios, frequencies, 'o', label='simulated')
swing.set_xlabel('cart mass m1 (bob mass 1)')
swing.set_ylabel('angular frequency of small swings')
swing.set_title('A lighter cart swings faster')
swing.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the cart and the pendulum keep their horizontal
# momentum without a force.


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


check_system(CartPendulumSystem(theta=0.5, y=0.0, m1=1.0, m2=1.0, l=1.0))
names = ("cart.y'", 'cart.theta', "cart.theta'")
velocity, theta, omega = _series(_run(CartPendulumSystem(theta=1.0, m1=2.0, m2=1.0), 10.0, 0.05), *names)
assert np.abs(3.0 * velocity + omega * np.cos(theta)).max() < 1e-8
assert np.ptp(velocity) > 0.1
