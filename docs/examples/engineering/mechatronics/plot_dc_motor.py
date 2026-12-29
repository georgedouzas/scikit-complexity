"""
# DC motor

A voltage source drives a resistor, an inductor, and the armature of a motor in series. The current exerts a torque on
a rotor with viscous friction, and the spinning armature opposes the source with a voltage of its own, so the speed
settles at `k V / (R b + k^2)`.
"""

# %%
# The default motor runs from rest for ten seconds. The default blueprint shows the speed and the current.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, function, oo, sin, var
from sage.sets.real_set import RealSet
from scipy.linalg import expm

from shared.checks import check_system, expect_error
from shared.engineering.electrical import (
    BranchInteraction,
    GroundInteraction,
    InductorInteraction,
    ResistorInteraction,
    VoltageSourceInteraction,
)
from shared.general.mechanics import EulerLagrangeInteraction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

POSITIVE = RealSet.open(0, oo)


class InertiaElement(Element):
    """Rotating inertia of the angle `phi`, a coordinate of a Lagrangian.

    The rotation of `DcMotorSystem` holds the moment of inertia and the viscous friction.

    Args:
        label:
            The label of the element, unique among the components of its system.

        phi:
            The initial angle, whose derivative `phi'` is the angular velocity.
    """

    def __init__(
        self,
        label: str,
        *,
        phi: object = 0.0,
    ) -> None:
        super().__init__(label)
        self.phi = phi


class MotorCouplingInteraction(BranchInteraction):
    """Winding of a motor between the nodes `a` and `b` that drives an inertia with the motor constant `k`.

    The voltage of the winding is the back electromotive force `k phi'` of the angle `phi` of the rotor, and its current
    `i`, from `a` to `b`, exerts the torque `k i` on the angle, which adds to the Euler-Lagrange equation of the angle.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the node the current leaves.

        b:
            The path of the node the current enters.

        winding:
            The path of the element that holds the current `i` of the winding.

        rotor:
            The path of the inertia, whose angle is `phi`.

        k:
            The motor constant.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Role,
        b: Role,
        winding: Role,
        rotor: Role,
        k: Annotated[float, POSITIVE] = 1.0,
    ) -> None:
        super().__init__(label, a=a, b=b)
        self.winding = winding
        self.rotor = rotor
        self.k = k

    def _get_branch_laws(self, s: SimpleNamespace) -> list[DynamicLaw | StaticLaw]:
        """Return the back electromotive force, the current into both balances, and the torque on the angle."""
        i, phi = s.get_value(f'{self.winding}.i'), s.get_value(f'{self.rotor}.phi')
        a, b, k = s.get_value(f'{self.a}.v'), s.get_value(f'{self.b}.v'), s.get_value('k')
        return [
            StaticLaw(constraint=a - b == k * s.get_value(f'{self.rotor}.phi', order=1), over=i),
            StaticLaw(constraint=-i == 0, over=a),
            StaticLaw(constraint=i == 0, over=b),
            StaticLaw(constraint=-k * i == 0, over=phi),
        ]


def _get_speed_of_rotor(s: SimpleNamespace) -> Expression:
    """Return the angular velocity of the rotor."""
    speed: Expression = s.rotor.phi.diff(s.t)
    return speed


def _get_current_of_winding(s: SimpleNamespace) -> Expression:
    """Return the current of the winding."""
    current: Expression = s.winding.i
    return current


class DcMotorSystem(BaseSystem):
    """A DC motor whose armature circuit drives an inertia.

    The armature circuit is made of components and the inertia is on a Lagrangian coordinate. A voltage source drives a
    resistor, an inductor, and the armature in series. The armature has the voltage `k phi'`, and its current exerts the
    torque `k i` on the angle of an inertia with viscous friction, so the angular velocity settles at
    `k V / (R b + k^2)`. The system has the angle `rotor.phi`, the angular velocity `rotor.phi'`, and the current
    `winding.i`.

    Args:
        V:
            The voltage of the source.

        R:
            The resistance of the armature circuit.

        L:
            The inductance of the armature circuit.

        k:
            The motor constant.

        J:
            The moment of inertia of the rotor.

        b:
            The coefficient of viscous friction of the rotor.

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
        - Fritzson 2015
    """

    _topics = ('mechatronics', 'circuit', 'acausal components', 'euler-lagrange', 'ode')
    _observables = (
        Observable('speed', _get_speed_of_rotor),
        Observable('current', _get_current_of_winding),
    )

    def __init__(
        self,
        *,
        V: float = 12.0,
        R: float = 1.0,
        L: float = 0.5,
        k: float = 0.5,
        J: float = 0.1,
        b: float = 0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.V = V
        self.R = R
        self.L = L
        self.k = k
        self.J = J
        self.b = b

    def _check(self) -> None:
        """Raise an error for a moment of inertia or a friction of the rotor that is not positive.

        Raises:
            ValidationError:
                The moment of inertia `J` or the friction `b` is not positive, named in the message.
        """
        super()._check()
        for name, value in (('J', self.J), ('b', self.b)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _get_rotor_lagrangian(s: SimpleNamespace) -> Expression:
        """Return the kinetic energy of the rotor."""
        energy: Expression = s.get_value('J') * s.get_value('rotor.phi', order=1) ** 2 / 2
        return energy

    @staticmethod
    def _get_rotor_dissipation(s: SimpleNamespace) -> Expression:
        """Return the Rayleigh dissipation of the viscous friction of the rotor."""
        dissipation: Expression = s.get_value('b') * s.get_value('rotor.phi', order=1) ** 2 / 2
        return dissipation

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        return System(
            self.label,
            components=[
                *[Element(name, states={'v': 0.0}) for name in ('supply', 'middle', 'terminal', 'neutral')],
                *[Element(name, states={'i': 0.0}) for name in ('source', 'coil', 'winding', 'earth')],
                InertiaElement('rotor'),
                VoltageSourceInteraction('mains', a='supply', b='neutral', branch='source', V=self.V),
                ResistorInteraction('resistor', a='supply', b='middle', R=self.R),
                InductorInteraction('inductor', a='middle', b='terminal', branch='coil', L=self.L),
                GroundInteraction('ground', node='neutral', branch='earth'),
                EulerLagrangeInteraction(
                    'rotation',
                    target='rotor',
                    coordinates='phi',
                    lagrangian=self._get_rotor_lagrangian,
                    dissipation=self._get_rotor_dissipation,
                    constants={'J': self.J, 'b': self.b},
                ),
                MotorCouplingInteraction(
                    'motor',
                    a='terminal',
                    b='neutral',
                    winding='winding',
                    rotor='rotor',
                    k=self.k,
                ),
            ],
        )


SYSTEM = 'dc_motor'

V, R, k, b = 12.0, 1.0, 0.5, 0.2
system = DcMotorSystem(V=V, R=R, k=k, b=b)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.05, observers=[observer])

# %%
# Speed and current
# -----------------
# The current peaks while the motor starts against little opposing voltage, then falls as the speed rises to the closed
# form.

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(trajectory.times, trajectory.get_values('speed'), label='speed')
ax.plot(trajectory.times, trajectory.get_values('current'), label='current')
ax.axhline(k * V / (R * b + k**2), color='black', linestyle='--', label='closed form of the speed')
ax.set_xlabel('time')
ax.set_title('A motor starting from rest')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the motor settles at its closed-form speed and current.
# The general Euler-Lagrange interaction, which the rotor uses, gives the equations of motion of a Lagrangian.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(DcMotorSystem(V=V, R=R, k=k, b=b))

checked = DcMotorSystem(V=V, R=R, k=k, b=b).prepare().simulate(horizon=_horizon(40, 0.05))
speed = k * V / (R * b + k**2)
assert np.isclose(checked.get_values("rotor.phi'")[-1], speed, rtol=0.01)
assert np.isclose(checked.get_values('winding.i')[-1], b * speed / k, rtol=0.01)

checked = DcMotorSystem().prepare().simulate(horizon=_horizon(20, 0.1))
assert np.isclose(checked.get_values('speed')[-1], checked.get_values("rotor.phi'")[-1])
assert np.isclose(checked.get_values('current')[-1], checked.get_values('winding.i')[-1])


DAMPING, FORCE, OMEGA = 0.3, 0.5, 1.3


class PendulumInteraction(Interaction):
    """Damped and driven pendulum written as an equation by hand."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the equation of the pendulum."""
        super()._prepare(context)
        q, t = context.get_value(f'{self.target}.q'), context.get_value('time')
        rate = -sin(q) - DAMPING * q.diff(t) + FORCE * cos(OMEGA * t)
        self.laws_ = [DynamicLaw(target=q.diff(t, 2), rate=rate)]


class SpringInteraction(EulerLagrangeInteraction):
    """Spring between the angles of two elements, whose Lagrangian holds only the energy of the spring."""

    def __init__(self, label: str, *, first: Role, second: Role) -> None:
        super().__init__(label, target=first, coordinates='q')
        self.first = first
        self.second = second

    def _get_lagrangian(self, s: SimpleNamespace) -> Expression:
        """Return minus the energy of the spring."""
        return -((s.get_value(f'{self.second}.q') - s.get_value(f'{self.first}.q')) ** 2) / 2


def _run_euler_lagrange(elements, interactions, until, dt=0.1):
    """Return the trajectory of a system solved to a tight tolerance."""
    solver = ScipyODESolver(rtol=1e-10, atol=1e-12)
    system = System(components=[*elements, *interactions], solver=solver)
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


def _check_simulate_matches_the_equation_of_a_damped_driven_pendulum() -> None:
    """Check that the Lagrangian, the dissipation, and the forcing of a pendulum give its equation of motion."""
    pendulum = EulerLagrangeInteraction(
        'pendulum',
        target='bob',
        coordinates='q',
        lagrangian=lambda s: s.get_value('bob.q', order=1) ** 2 / 2 + cos(s.get_value('bob.q')),
        dissipation=lambda s: DAMPING * s.get_value('bob.q', order=1) ** 2 / 2,
        forcing=lambda s: FORCE * cos(OMEGA * s.get_value('time')),
    )
    by_lagrangian = _run_euler_lagrange([Element('bob', states={'q': 1.0})], [pendulum], 10.0)
    by_hand = _run_euler_lagrange(
        [Element('bob', states={'q': 1.0})],
        [PendulumInteraction('pendulum', target='bob')],
        10.0,
    )
    np.testing.assert_allclose(by_lagrangian.get_values('bob.q'), by_hand.get_values('bob.q'), atol=1e-7)


def _check_simulate_holds_an_inertia_of_the_element_fixed_beside_a_constraint() -> None:
    """Check that an inertia `J` read from the element stays a constant beside an algebraic state.

    The rotor `J q'' = -b q'` keeps the velocity `exp(-b t / J)` while a node holds a value fixed by a constraint.
    """
    rotor = EulerLagrangeInteraction(
        'rotor',
        target='wheel',
        coordinates='q',
        lagrangian=lambda s: s.get_value('wheel.J') * s.get_value('wheel.q', order=1) ** 2 / 2,
        dissipation=lambda s: s.get_value('wheel.b') * s.get_value('wheel.q', order=1) ** 2 / 2,
    )
    hold = Interaction(
        'hold',
        laws=lambda s: [
            StaticLaw(
                constraint=s.get_value('node.v') == s.get_value('wheel.q').diff(s.get_value('time')),
                over=s.get_value('node.v'),
            ),
        ],
    )
    wheel = Element('wheel', states={'q': 0.0, "q'": 1.0}, constants={'J': 2.0, 'b': 1.0})
    trajectory = _run_euler_lagrange([wheel, Element('node', states={'v': 1.0})], [rotor, hold], 2.0)
    np.testing.assert_allclose(trajectory.get_values("wheel.q'"), np.exp(-trajectory.times / 2), atol=1e-6)


def _check_simulate_solves_a_mass_matrix_of_several_coordinates() -> None:
    """Check that coordinates coupled through their velocities follow `M q'' = -q` for the mass matrix `M`."""
    coupled = EulerLagrangeInteraction(
        'coupled',
        target='pair',
        coordinates=('a', 'b'),
        lagrangian=lambda s: (
            s.get_value('pair.a', order=1) ** 2 / 2
            + s.get_value('pair.b', order=1) ** 2 / 2
            + s.get_value('pair.a', order=1) * s.get_value('pair.b', order=1) / 2
            - (s.get_value('pair.a') ** 2 + s.get_value('pair.b') ** 2) / 2
        ),
    )
    trajectory = _run_euler_lagrange([Element('pair', states={'a': 1.0, 'b': 0.0})], [coupled], 5.0)
    inverse = np.linalg.inv(np.array([[1.0, 0.5], [0.5, 1.0]]))
    generator = np.block([[np.zeros((2, 2)), np.eye(2)], [-inverse, np.zeros((2, 2))]])
    expected = np.array([expm(generator * time) @ [1.0, 0.0, 0.0, 0.0] for time in trajectory.times])
    np.testing.assert_allclose(trajectory.get_values('pair.a'), expected[:, 0], atol=1e-7)
    np.testing.assert_allclose(trajectory.get_values('pair.b'), expected[:, 1], atol=1e-7)


def _check_prepare_rejects_a_forcing_of_another_size() -> None:
    """Check that a forcing with more forces than coordinates is rejected."""
    t = var('t')
    q = function('q')(t)
    interaction = EulerLagrangeInteraction(
        'swing',
        target='bob',
        coordinates='q',
        lagrangian=lambda s: s.get_value('bob.q') ** 2,
        forcing=lambda s: [1, 2],
    )
    with expect_error(ValidationError, '2 forces for 1 coordinates'):
        interaction._prepare_in(SimpleNamespace(target=SimpleNamespace(q=q), t=t))


def _check_prepare_rejects_a_lagrangian_that_is_not_callable() -> None:
    """Check that `prepare` rejects a Lagrangian that is not a function."""
    with expect_error(ValidationError, 'lagrangian'):
        EulerLagrangeInteraction('swing', target='bob', lagrangian='kinetic').prepare()


def _check_simulate_adds_the_equations_of_one_coordinate_from_several_interactions() -> None:
    """Check that a coupling Lagrangian adds to the free ones: two equal masses exchange the energy of their modes."""
    free = [
        EulerLagrangeInteraction(
            f'free_{label}',
            target=label,
            coordinates='q',
            lagrangian=lambda s, label=label: s.get_value(f'{label}.q', order=1) ** 2 / 2
            - s.get_value(f'{label}.q') ** 2 / 2,
        )
        for label in ('left', 'right')
    ]
    elements = [Element('left', states={'q': 1.0}), Element('right', states={'q': 1.0})]
    trajectory = _run_euler_lagrange(
        elements,
        [*free, SpringInteraction('spring', first='left', second='right')],
        1.0,
        dt=1.0,
    )
    np.testing.assert_allclose(trajectory.get_values('left.q')[-1], np.cos(1.0), atol=1e-7)
    np.testing.assert_allclose(trajectory.get_values('right.q')[-1], np.cos(1.0), atol=1e-7)


_check_simulate_matches_the_equation_of_a_damped_driven_pendulum()
_check_simulate_holds_an_inertia_of_the_element_fixed_beside_a_constraint()
_check_simulate_solves_a_mass_matrix_of_several_coordinates()
_check_prepare_rejects_a_forcing_of_another_size()
_check_prepare_rejects_a_lagrangian_that_is_not_callable()
_check_simulate_adds_the_equations_of_one_coordinate_from_several_interactions()
