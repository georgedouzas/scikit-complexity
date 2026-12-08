"""Spring systems.

The module holds masses on springs and dampers between walls.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.particles import (
    InertiaInteraction,
    LinearDragInteraction,
    PeriodicForceInteraction,
    RestoringForceInteraction,
)


class ElasticLinkInteraction(Interaction):
    """Spring of stiffness `k` and rest length `length` between two masses on a line.

    The energy is `k (|x1 - x2| - length)² / 2`, so the masses follow `m1 x1'' = f` and `m2 x2'' = -f`, with the force
    `f = -k (|x1 - x2| - length) (x1 - x2) / |x1 - x2|`, with the masses of the interactions `inertia`. It is the
    spring between two carts, the bond of a diatomic molecule, or the coupling of two floors of a building.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first mass.

        second:
            The path of the second mass.

        k:
            The stiffness.

        length:
            The rest length.

        inertia:
            The labels of the interactions that hold the masses of the first and of the second mass.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.physics.common.particles import InertiaInteraction
        >>> from skcomplex.systems.physics.mechanics import ElasticLinkInteraction
        >>> left, right = Element('left', values={'x': 0.0}), Element('right', values={'x': 2.0})
        >>> inertias = [InertiaInteraction(f'{name}_inertia', target=name) for name in ('left', 'right')]
        >>> labels = ('left_inertia', 'right_inertia')
        >>> link = ElasticLinkInteraction('bond', first='left', second='right', k=1.0, length=1.0, inertia=labels)
        >>> system = System(elements=[left, right], interactions=[*inertias, link])
        >>> trajectory = system.prepare().simulate(horizon=np.arange(2.0))
        >>> round(float(trajectory.get_values('left.x')[-1] + trajectory.get_values('right.x')[-1]), 6)
        2.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
        length: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        inertia: tuple[str, str] = ('first_inertia', 'second_inertia'),
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.k = k
        self.length = length
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the accelerations of both masses.

        Args:
            context:
                The namespace of the two masses, the time `t`, and the parameters.
        """
        super()._prepare(context)
        t, first, second = context.t, context.first, context.second
        gap = first.x - second.x
        distance = sqrt(gap**2)
        force = -context.k * (distance - context.length) * gap / distance
        first_mass, second_mass = (getattr(context, label).mass for label in self.inertia)
        self.laws_ = [
            RateLaw(first.x.diff(t, 2), force / first_mass),
            RateLaw(second.x.diff(t, 2), -force / second_mass),
        ]


class TwoMassSpringDamperSystem(BaseSystem):
    """Two masses between two walls, with dampers and forces.

    Springs tie the masses to the walls and to each other.

    The first mass rests at `x01 = l1` and the second at `x02 = l1 + l2`. They follow `m1 x1'' = -k1 (x1 - x01) + k ((x2
    - x1) - (x02 - x01)) - b1 x1' + F1 cos(ω1 t)` and `m2 x2'' = -k ((x2 - x1) - (x02 - x01)) - k2 (x2 - x02) - b2 x2' +
    F2 cos(ω2 t)`. The system has the masses `first` and `second` and their positions `first.x` and `second.x`, and
    the interactions `first_inertia` and `second_inertia` hold their masses.

    `simulate()` runs to time 30 in frames 0.05 apart by default.

    Args:
        x1:
            The initial position of the first mass.

        x2:
            The initial position of the second mass.

        m1:
            The first mass.

        m2:
            The second mass.

        k1:
            The stiffness of the spring between the left wall and the first mass.

        k2:
            The stiffness of the spring between the second mass and the right wall.

        k:
            The stiffness of the spring between the masses.

        b1:
            The damping coefficient of the first mass.

        b2:
            The damping coefficient of the second mass.

        l1:
            The rest length of the first spring.

        l2:
            The rest length of the middle spring.

        F1:
            The amplitude of the periodic force on the first mass.

        F2:
            The amplitude of the periodic force on the second mass.

        omega1:
            The angular frequency of the force on the first mass.

        omega2:
            The angular frequency of the force on the second mass.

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

    Examples:
        >>> from skcomplex.systems.physics.mechanics import TwoMassSpringDamperSystem
        >>> TwoMassSpringDamperSystem(l1=2.0).prepare().system_.interactions[2].center
        2.0
    """

    _horizon = np.arange(601) * 0.05

    _topics = ('mechanics', 'ode', 'oscillation', 'normal modes', 'forcing')

    def __init__(
        self,
        *,
        x1: float = 1.2,
        x2: float = 2.0,
        m1: float = 1.0,
        m2: float = 1.0,
        k1: float = 1.0,
        k2: float = 1.0,
        k: float = 1.0,
        b1: float = 0.0,
        b2: float = 0.0,
        l1: float = 1.0,
        l2: float = 1.0,
        F1: float = 0.0,
        F2: float = 0.0,
        omega1: float = 1.0,
        omega2: float = 1.0,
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
        self.x1 = x1
        self.x2 = x2
        self.m1 = m1
        self.m2 = m2
        self.k1 = k1
        self.k2 = k2
        self.k = k
        self.b1 = b1
        self.b2 = b2
        self.l1 = l1
        self.l2 = l2
        self.F1 = F1
        self.F2 = F2
        self.omega1 = omega1
        self.omega2 = omega2

    def _build_system(self) -> System:
        """Return the system of two masses between two walls, with springs, dampers, and forces."""
        rest1, rest2 = self.l1, self.l1 + self.l2
        return System(
            self.label,
            elements=[
                Element('first', values={'x': self.x1}),
                Element('second', values={'x': self.x2}),
            ],
            interactions=[
                InertiaInteraction('first_inertia', target='first', mass=self.m1),
                InertiaInteraction('second_inertia', target='second', mass=self.m2),
                RestoringForceInteraction(
                    'left_spring',
                    target='first',
                    k=self.k1,
                    center=rest1,
                    inertia='first_inertia',
                ),
                RestoringForceInteraction(
                    'right_spring',
                    target='second',
                    k=self.k2,
                    center=rest2,
                    inertia='second_inertia',
                ),
                ElasticLinkInteraction('middle_spring', first='first', second='second', k=self.k, length=self.l2),
                LinearDragInteraction('first_damper', target='first', gamma=self.b1, inertia='first_inertia'),
                LinearDragInteraction('second_damper', target='second', gamma=self.b2, inertia='second_inertia'),
                PeriodicForceInteraction(
                    'first_force',
                    target='first',
                    F=self.F1,
                    omega=self.omega1,
                    inertia='first_inertia',
                ),
                PeriodicForceInteraction(
                    'second_force',
                    target='second',
                    F=self.F2,
                    omega=self.omega2,
                    inertia='second_inertia',
                ),
            ],
        )
