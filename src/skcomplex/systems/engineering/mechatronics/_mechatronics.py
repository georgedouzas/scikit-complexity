"""Mechatronic systems: a DC motor and a quarter-car suspension.

The DC motor is built from components and a Lagrangian.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, ConstraintLaw, RateLaw
from ....core.components.laws.utils import step
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.mechanics import EulerLagrangeInteraction
from ..common.electrical import (
    BranchInteraction,
    GroundInteraction,
    InductorInteraction,
    ResistorInteraction,
    VoltageSourceInteraction,
)
from ..common.mechanics import SpringDamperInteraction

POSITIVE = RealSet.open(0, oo)


class InertiaElement(Element):
    """Rotating inertia of the angle `phi`, a coordinate of a Lagrangian.

    The rotation of `DcMotorSystem` holds the moment of inertia and the viscous friction.

    Args:
        label:
            The label of the element, unique among the components of its system.

        phi:
            The initial angle, whose derivative `phi'` is the angular velocity.

    Examples:
        >>> from skcomplex.systems.engineering.mechatronics import InertiaElement
        >>> InertiaElement('rotor', phi=0.5).phi
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        phi: object = 0.0,
    ) -> None:
        super().__init__(label)
        self.phi = phi


class TireInteraction(Interaction):
    """Tire spring between a wheel and a road that steps up to `height` at the time `at`.

    The tire pushes the wheel with the force `kt (road - y)`, which accelerates the wheel divided by its mass, a
    parameter of the suspension of the car, which holds the masses of both coordinates.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element that holds the wheel.

        state:
            The name of the displacement of the wheel.

        mass:
            The parameter of another interaction that holds the mass of the wheel, as `'<interaction>.<name>'`,
            such as `'suspension.m2'`.

        kt:
            The stiffness of the tire.

        height:
            The height of the road step.

        at:
            The time of the road step.

    Examples:
        >>> from skcomplex.systems.engineering.mechatronics import TireInteraction
        >>> TireInteraction('tire', target='car', height=0.1).height
        0.1
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'y2',
        mass: str = 'suspension.m2',
        kt: Annotated[float, POSITIVE] = 160000.0,
        height: float = 0.05,
        at: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.mass = mass
        self.kt = kt
        self.height = height
        self.at = at

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the wheel by the tire.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        wheel, t = getattr(context.target, self.state), context.t
        force = context.kt * (step(t, context.at, context.height) - wheel)
        self.laws_: list[BaseLaw] = [RateLaw(wheel.diff(t, 2), force / self._read_parameter(context, self.mass))]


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

    Examples:
        >>> from skcomplex.systems.engineering.mechatronics import MotorCouplingInteraction
        >>> MotorCouplingInteraction('motor', a='terminal', b='neutral', winding='winding', rotor='rotor', k=0.5).k
        0.5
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

    def _get_branch_laws(self, s: SimpleNamespace) -> list[BaseLaw]:
        """Return the back electromotive force, the current into both balances, and the torque on the angle."""
        i, phi = s.winding.i, s.rotor.phi
        return [
            ConstraintLaw(s.a.v - s.b.v, s.k * phi.diff(s.t), target=i),
            ConstraintLaw(-i, 0, target=s.a.v),
            ConstraintLaw(i, 0, target=s.b.v),
            ConstraintLaw(-s.k * i, 0, target=phi),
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

    `simulate()` runs to time 10 in frames 0.01 apart by default.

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

    Examples:
        >>> from skcomplex.systems.engineering.mechatronics import DcMotorSystem
        >>> DcMotorSystem(k=0.3).prepare().system_.interactions[-1].k
        0.3
    """

    _horizon = np.arange(1001) * 0.01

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
        energy: Expression = s.J * s.target.phi.diff(s.t) ** 2 / 2
        return energy

    @staticmethod
    def _get_rotor_dissipation(s: SimpleNamespace) -> Expression:
        """Return the Rayleigh dissipation of the viscous friction of the rotor."""
        dissipation: Expression = s.b * s.target.phi.diff(s.t) ** 2 / 2
        return dissipation

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        return System(
            self.label,
            elements=[
                *[Element(name, values={'v': 0.0}) for name in ('supply', 'middle', 'terminal', 'neutral')],
                *[Element(name, values={'i': 0.0}) for name in ('source', 'coil', 'winding', 'earth')],
                InertiaElement('rotor'),
            ],
            interactions=[
                VoltageSourceInteraction('mains', a='supply', b='neutral', branch='source', V=self.V),
                ResistorInteraction('resistor', a='supply', b='middle', R=self.R),
                InductorInteraction('inductor', a='middle', b='terminal', branch='coil', L=self.L),
                GroundInteraction('ground', node='neutral', branch='earth'),
                EulerLagrangeInteraction(
                    'rotation',
                    target='rotor',
                    states='phi',
                    lagrangian=self._get_rotor_lagrangian,
                    dissipation=self._get_rotor_dissipation,
                    params={'J': self.J, 'b': self.b},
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


def _get_spring_energy(s: SimpleNamespace) -> Expression:
    """Return the energy of the suspension spring and of the tire on the road step."""
    road = step(s.t, s.tire.at, s.tire.height)
    energy: Expression = s.suspension.k * (s.car.y1 - s.car.y2) ** 2 / 2 + s.tire.kt * (s.car.y2 - road) ** 2 / 2
    return energy


class QuarterCarSystem(BaseSystem):
    """A quarter-car suspension driving over a road step.

    A body of mass `m1` rests on a spring and a damper above a wheel of mass `m2`, and a tire spring joins the wheel to
    the road, which steps to `height` at time `at`. Both displacements settle at the height of the step. The system has
    the displacements `car.y1` of the body and `car.y2` of the wheel.

    `simulate()` runs to time 10 in frames 0.005 apart by default.

    Args:
        height:
            The height of the road step.

        at:
            The time of the road step.

        m1:
            The mass of the body.

        m2:
            The mass of the wheel.

        k:
            The stiffness of the suspension.

        b:
            The damping of the suspension.

        kt:
            The stiffness of the tire.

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

    Examples:
        >>> from skcomplex.systems.engineering.mechatronics import QuarterCarSystem
        >>> QuarterCarSystem(height=0.1).prepare().system_.interactions[0].height
        0.1
    """

    _horizon = np.arange(2001) * 0.005

    _topics = ('mechatronics', 'suspension', 'mass spring damper', 'ode', 'second order')
    _observables = (Observable('energy', _get_spring_energy),)

    def __init__(
        self,
        *,
        height: float = 0.05,
        at: float = 0.5,
        m1: float = 250.0,
        m2: float = 30.0,
        k: float = 16000.0,
        b: float = 1000.0,
        kt: float = 160000.0,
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
        self.height = height
        self.at = at
        self.m1 = m1
        self.m2 = m2
        self.k = k
        self.b = b
        self.kt = kt

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        car = Element('car', values={'y1': 0.0, 'y2': 0.0})
        suspension = SpringDamperInteraction(
            'suspension',
            target='car',
            states=('y1', 'y2'),
            m1=self.m1,
            m2=self.m2,
            k=self.k,
            b=self.b,
        )
        tire = TireInteraction('tire', target='car', kt=self.kt, height=self.height, at=self.at)
        return System(self.label, elements=[car], interactions=[tire, suspension])
