"""Energy harvesters: circuits that turn vibrations into electric energy."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.mechanics import SpringDamperInteraction


class RoadInteraction(Interaction):
    """Tyre between the unsprung mass of a car and a road of the profile `z(t) = A sin(omega t)`.

    The tyre pushes the mass with the force `-k1 (y1 - z(t))`, which accelerates it divided by the mass, a parameter
    of the suspension of the car, which holds the masses of both coordinates.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the unsprung mass.

        state:
            The name of the displacement of the unsprung mass.

        mass:
            The parameter of another interaction that holds the unsprung mass, as `'<interaction>.<name>'`,
            such as `'suspension.m1'`.

        k1:
            The stiffness of the tyre.

        A:
            The amplitude of the road profile.

        omega:
            The angular frequency of the road profile.

    Examples:
        >>> from skcomplex.systems.engineering.circuits import RoadInteraction
        >>> RoadInteraction('road', target='harvester', A=0.02).A
        0.02
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'y1',
        mass: str = 'suspension.m1',
        k1: Annotated[float, RealSet.closed_open(0, oo)] = 200000.0,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 9.42,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.mass = mass
        self.k1 = k1
        self.A = A
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the unsprung mass by the tyre on the road.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        y1, t = getattr(context.target, self.state), context.t
        force = -context.k1 * (y1 - context.A * sin(context.omega * t))
        self.laws_: list[BaseLaw] = [RateLaw(y1.diff(t, 2), force / self._read_parameter(context, self.mass))]


def _get_piezo_voltage(s: SimpleNamespace) -> Expression:
    """Return the voltage of the piezoelectric bar, `n d k2 (y2 - y1) / C`, with the constants of the suspension."""
    harvester, bar = s.harvester, s.suspension
    return bar.n * bar.d * bar.k * (harvester.y2 - harvester.y1) / bar.C


class VibrationEnergyHarvesterSystem(BaseSystem):
    """A dual-mass piezoelectric harvester in a car suspension.

    The roughness of the road drives it. The unsprung and sprung masses follow
    `m1 y1'' + b (y1' - y2') + k2 (y1 - y2) + k1 (y1 - z(t)) = 0` and `m2 y2'' + b (y2' - y1') + k2 (y2 - y1) = 0`, with
    the road profile `z(t) = A sin(ω t)`. A lever with arm ratio `n` presses a piezoelectric bar of constant `d` and
    capacitance `C`, whose charge is `n d k2 (y2 - y1)` and whose voltage is the observable `voltage`. The damper `b`
    stands for the energy the bar absorbs. The system has the displacements `harvester.y1` and `harvester.y2`, and the
    observable `voltage`.

    `simulate()` runs to time 10 in frames 0.01 apart by default.

    Args:
        m1:
            The unsprung mass.

        m2:
            The sprung mass.

        k1:
            The stiffness of the tyre.

        k2:
            The stiffness of the suspension spring.

        b:
            The damping coefficient of the harvester.

        A:
            The amplitude of the road profile.

        omega:
            The angular frequency of the road profile.

        n:
            The ratio of the arms of the lever.

        d:
            The piezoelectric constant of the bar.

        C:
            The capacitance of the bar.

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
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.engineering.circuits import VibrationEnergyHarvesterSystem
        >>> VibrationEnergyHarvesterSystem(b=1000.0).prepare().system_.interactions[1].b
        1000.0
    """

    _horizon = np.arange(1001) * 0.01

    _topics = ('energy harvesting', 'piezoelectric', 'vibration', 'vehicles', 'ode')
    _observables = (Observable('voltage', _get_piezo_voltage),)

    def __init__(
        self,
        *,
        m1: float = 40.0,
        m2: float = 400.0,
        k1: float = 2.0e5,
        k2: float = 2.0e4,
        b: float = 1500.0,
        A: float = 0.01,
        omega: float = 9.42,
        n: float = 10.0,
        d: float = 4.0e-10,
        C: float = 1.0e-8,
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
        self.m1 = m1
        self.m2 = m2
        self.k1 = k1
        self.k2 = k2
        self.b = b
        self.A = A
        self.omega = omega
        self.n = n
        self.d = d
        self.C = C

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        suspension = SpringDamperInteraction(
            'suspension',
            target='harvester',
            states=('y1', 'y2'),
            m1=self.m1,
            m2=self.m2,
            k=self.k2,
            b=self.b,
            params={'n': self.n, 'd': self.d, 'C': self.C},
        )
        road = RoadInteraction('road', target='harvester', k1=self.k1, A=self.A, omega=self.omega)
        return System(
            self.label,
            elements=[Element('harvester', values={'y1': 0.0, 'y2': 0.0})],
            interactions=[road, suspension],
        )
