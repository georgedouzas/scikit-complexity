"""String systems.

The module covers chains of masses on springs, guitar strings, and standing waves on a continuous string.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, oo, sin, sqrt, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import laplacian
from ....core.components.spaces import BaseSpace, ContinuousSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SymplecticSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.elements import PointElement
from ...general.gradients import GradientInteraction
from ..common.particles import InertiaInteraction

SPRING_CHAIN_SOLVER = SymplecticSolver(dt=0.01)


class WaveStringElement(Element):
    """Sites of a string, with the transverse displacement `u`.

    Args:
        label:
            The label of the string.

        u:
            The initial displacement, one value or one per site.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.waves import WaveStringElement
        >>> WaveStringElement('site', u=0.5).u
        0.5
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class WaveTensionInteraction(Interaction):
    """Tension of a string, which accelerates its displacement as the wave equation `u'' = c^2 laplacian(u)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the string.

        c:
            The wave speed.

    Examples:
        >>> from skcomplex.systems.physics.waves import WaveTensionInteraction
        >>> WaveTensionInteraction('tension', target='string', c=2.0).c
        2.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        c: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the displacement of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        u = context.target.u
        self.laws_ = [RateLaw(u.diff(context.t, 2), context.c**2 * laplacian(u))]


class PotentialEnergyInteraction(GradientInteraction):
    """Potential energy of the positions of particles.

    Its force on every particle changes its velocity.

    The force `-dU/dx` on every particle, divided by its mass `m`, gives the second derivative of its position,
    `x'' = -dU/dx / m`, with the mass `s.<inertia>.mass` of the interaction that holds it. A subclass binds one role
    per particle and returns the energy from `_get_potential`, or a user passes the energy as `potential`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle or particle group.

        potential:
            A function of the namespace that returns the energy, or `None` for a subclass that returns it.

        states:
            The name of the vector state that holds the position of every particle.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`, or
            the labels of the interactions that hold the masses of the first and of the second body of a pair.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.elements import PointElement
        >>> from skcomplex.systems.physics.common.particles import InertiaInteraction
        >>> from skcomplex.systems.physics.waves import PotentialEnergyInteraction
        >>> ball = PointElement('ball', x=np.array([1.0]))
        >>> inertia = InertiaInteraction('inertia', target='ball', mass=2.0)
        >>> trap = PotentialEnergyInteraction('trap', target='ball', potential=lambda s: s.target.x[0] ** 2)
        >>> system = System(elements=[ball], interactions=[inertia, trap]).prepare()
        >>> round(float(system.simulate(horizon=np.arange(0.0, np.pi + np.pi / 2, np.pi)).get_values('ball.x')[-1][0]), 3)
        -1.0
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        potential: Callable[[SimpleNamespace], object] | None = None,
        states: str | tuple[str, ...] = 'x',
        inertia: str | tuple[str, str] = 'inertia',
    ) -> None:
        super().__init__(label, target=target, states=states, potential=potential, inertia=inertia)


class HarmonicPotentialInteraction(PotentialEnergyInteraction):
    """Harmonic potential that pulls a particle towards a center.

    The energy is `k * |x - center|**2 / 2`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle.

        k:
            The stiffness.

        center:
            The center. A number applies to every component.

        states:
            The name of the vector state that holds the position of the particle.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`.

    Examples:
        >>> from skcomplex.systems.physics.waves import HarmonicPotentialInteraction
        >>> HarmonicPotentialInteraction('trap', target='ball', k=2.0).k
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
        center: npt.ArrayLike = 0.0,
        states: str = 'x',
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label, target=target, states=states, inertia=inertia)
        self.k = k
        self.center = center

    def _get_center(self, s: SimpleNamespace) -> object:
        """Return the center, the hook a subclass overrides to move it."""
        return s.center

    def _get_potential(self, s: SimpleNamespace) -> Expression:
        """Return `k * |x - center|**2 / 2`.

        Args:
            s:
                The namespace of the symbols the energy can use.

        Returns:
            energy:
                The potential energy as a symbolic expression.
        """
        position, center = getattr(s.target, self._get_names()[0]), self._get_center(s)
        if not isinstance(center, FreeModuleElement):
            center = vector(SR, [center] * len(position))
        displacement = position - center
        return s.k * displacement.dot_product(displacement) / 2


class SpringInteraction(PotentialEnergyInteraction):
    """Spring between two particles.

    The energy is `k * (|x_first - x_second| - length)**2 / 2`, and its gradient moves both particles.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first particle.

        second:
            The path of the second particle.

        k:
            The stiffness.

        length:
            The rest length.

        states:
            The name of the vector state that holds the positions of the particles.

        inertia:
            The labels of the interactions that hold the masses of the first and of the second particle.

    Examples:
        >>> from skcomplex.systems.physics.waves import SpringInteraction
        >>> SpringInteraction('spring', first='a', second='b', k=3.0, length=1.0).length
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
        length: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        states: str = 'x',
        inertia: tuple[str, str] = ('inertia', 'inertia'),
    ) -> None:
        super().__init__(label, target=first, states=states, inertia=inertia)
        self.first = first
        self.second = second
        self.k = k
        self.length = length

    def _get_potential(self, s: SimpleNamespace) -> Expression:
        """Return `k * (|x_first - x_second| - length)**2 / 2`.

        Args:
            s:
                The namespace of the symbols the energy can use.

        Returns:
            energy:
                The potential energy as a symbolic expression.
        """
        gap = getattr(s.first, self._get_names()[0]) - getattr(s.second, self._get_names()[0])
        return s.k * (sqrt(gap.dot_product(gap)) - s.length) ** 2 / 2


class DrivenAnchorInteraction(HarmonicPotentialInteraction):
    """Spring that ties a particle to an anchor point.

    The anchor oscillates transversally as `amplitude sin(omega t)`.

    The energy is `k |x - center - (0, amplitude sin(omega t))|² / 2`, and a zero amplitude gives a fixed anchor.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle.

        k:
            The stiffness of the spring.

        center:
            The rest position of the anchor.

        amplitude:
            The amplitude of the transverse motion of the anchor.

        omega:
            The angular frequency of the anchor.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`.

    Examples:
        >>> from skcomplex.systems.physics.waves import DrivenAnchorInteraction
        >>> DrivenAnchorInteraction('end', target='mass_0', center=[0.0, 0.0], amplitude=0.1).amplitude
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
        center: npt.ArrayLike = 0.0,
        amplitude: float = 0.0,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label, target=target, k=k, center=center, inertia=inertia)
        self.amplitude = amplitude
        self.omega = omega

    def _get_center(self, s: SimpleNamespace) -> Expression:
        """Return the position `center + (0, amplitude sin(omega t))` of the anchor."""
        return s.center + vector(SR, [0, s.amplitude * sin(s.omega * s.t)])


class SpringChainSystem(BaseSystem):
    """Masses joined in a row by springs of zero rest length between two anchors.

    The chain is a discrete string.

    The masses start evenly spaced between the anchors at `0` and `length`, stretched, so the chain carries tension.
    With `pluck`, the masses start on a triangle of that height peaking at the fraction `pluck_at` of the length, the
    pluck of a guitar string. With `amplitude`, the left anchor moves transversally as `amplitude sin(omega t)` and
    sends a transverse wave along the chain. Springs of zero rest length are linear, so the transverse modes are
    independent, with frequencies `2 sqrt(k / m) sin(n pi / (2 (N + 1)))`. The system has the masses `mass_<i>` and
    their positions `mass_<i>.x` in two dimensions, and the interaction `inertia_<i>` holds the mass of `mass_<i>`.

    `simulate()` runs to time 20 in frames 0.05 apart by default.

    Args:
        n_masses:
            The number of masses between the anchors.

        length:
            The distance between the anchors.

        k:
            The stiffness of every spring.

        mass:
            The mass of every mass.

        pluck:
            The initial transverse displacement of the plucked point.

        pluck_at:
            The plucked point, as a fraction of the length.

        amplitude:
            The amplitude of the transverse motion of the left anchor.

        omega:
            The angular frequency of the left anchor.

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
            The solver of the problem: `'auto'` for velocity Verlet with the step 0.01, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Argun et al. 2021

    Examples:
        >>> from skcomplex.systems.physics.waves import SpringChainSystem
        >>> len(SpringChainSystem(n_masses=4).prepare().system_.interactions)
        9
    """

    _horizon = np.arange(401) * 0.05

    _topics = ('waves', 'ode', 'springs', 'normal modes', 'mechanics')

    def __init__(
        self,
        *,
        n_masses: int = 15,
        length: float = 1.0,
        k: float = 1.0,
        mass: float = 0.01,
        pluck: float = 0.05,
        pluck_at: float = 0.5,
        amplitude: float = 0.0,
        omega: float = 2.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SPRING_CHAIN_SOLVER,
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
        self.n_masses = n_masses
        self.length = length
        self.k = k
        self.mass = mass
        self.pluck = pluck
        self.pluck_at = pluck_at
        self.amplitude = amplitude
        self.omega = omega

    @staticmethod
    def _pluck(positions: np.ndarray, length: float, height: float, at: float) -> np.ndarray:
        """Return the triangular shape of a plucked string.

        The string is pulled to a height at a fraction of its length.
        """
        peak = at * length
        return np.where(positions <= peak, height * positions / peak, height * (length - positions) / (length - peak))

    def _build_system(self) -> System:
        """Return masses joined in a row by springs of zero rest length between two anchors."""
        spacing = self.length / (self.n_masses + 1)
        positions = spacing * np.arange(1, self.n_masses + 1)
        heights = (
            self._pluck(positions, self.length, self.pluck, self.pluck_at) if self.pluck else np.zeros(self.n_masses)
        )
        masses = [
            PointElement(f'mass_{index}', x=[float(positions[index]), float(heights[index])])
            for index in range(self.n_masses)
        ]
        inertias = [
            InertiaInteraction(f'inertia_{index}', target=f'mass_{index}', mass=self.mass)
            for index in range(self.n_masses)
        ]
        springs = [
            SpringInteraction(
                f'spring_{index}',
                first=f'mass_{index}',
                second=f'mass_{index + 1}',
                k=self.k,
                inertia=(f'inertia_{index}', f'inertia_{index + 1}'),
            )
            for index in range(self.n_masses - 1)
        ]
        anchors = [
            DrivenAnchorInteraction(
                'left_end',
                target='mass_0',
                k=self.k,
                center=[0.0, 0.0],
                amplitude=self.amplitude,
                omega=self.omega,
                inertia='inertia_0',
            ),
            DrivenAnchorInteraction(
                'right_end',
                target=f'mass_{self.n_masses - 1}',
                k=self.k,
                center=[self.length, 0.0],
                inertia=f'inertia_{self.n_masses - 1}',
            ),
        ]
        return System(
            self.label,
            elements=masses,
            interactions=[*anchors, *springs, *inertias],
            space=ContinuousSpace(n_dim=2),
        )


class StandingWavesSystem(BaseSystem):
    """A string with fixed ends on `[-length / 2, length / 2]`.

    The string vibrates as a standing wave.

    The displacement follows the wave equation `u'' = c² laplacian(u)` on a lattice whose edges hold the string at
    zero. The string starts at rest in the mode `amplitude sin(harmonic pi (x + length / 2) / length)`, which oscillates
    in place with the period `2 length / (harmonic c)`, up to the discretization.
    The system has the displacement `string.u` and the velocity `string.u'`.

    `simulate()` runs to time 4 in frames 0.05 apart by default.

    Args:
        n_sites:
            The number of sites inside the string.

        length:
            The length of the string.

        c:
            The speed of the waves.

        harmonic:
            The number of half wavelengths along the string.

        amplitude:
            The initial amplitude.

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
        - Starkovich 2021

    Examples:
        >>> from skcomplex.systems.physics.waves import StandingWavesSystem
        >>> trajectory = StandingWavesSystem(n_sites=9).prepare().simulate(horizon=0.1)
        >>> trajectory.get_lattice('string.u').shape
        (3, 9)
    """

    _horizon = np.arange(81) * 0.05

    _topics = ('waves', 'field', 'pde', 'normal modes')

    def __init__(
        self,
        *,
        n_sites: int = 99,
        length: float = 2.0,
        c: float = 1.0,
        harmonic: int = 1,
        amplitude: float = 1.0,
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
        self.n_sites = n_sites
        self.length = length
        self.c = c
        self.harmonic = harmonic
        self.amplitude = amplitude

    def _build_system(self) -> System:
        """Return the system of a string with fixed ends that vibrates as a standing wave."""
        spacing = self.length / (self.n_sites + 1)
        positions = spacing * np.arange(1, self.n_sites + 1)
        shape = self.amplitude * np.sin(self.harmonic * math.pi * positions / self.length)
        space = LatticeSpace(self.n_sites, spacing=spacing, boundary='fixed', fill=0.0)
        return System(
            self.label,
            elements=[WaveStringElement('string', u=shape, space=space)],
            interactions=[WaveTensionInteraction('tension', target='string', c=self.c)],
        )
