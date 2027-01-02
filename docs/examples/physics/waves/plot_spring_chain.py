"""
# Spring chains and guitar string

Fifteen masses joined by springs between two fixed anchors form a discrete string. Plucked at its middle into a
triangle, the chain does not keep the triangle: its sharp corner splits into kinks that run to the ends and back, the
sum of the string's normal modes beating together.
"""

# %%
# The middle mass is pulled up by 0.05 of the length and the chain released at rest. The default blueprint draws the
# masses in the plane of the string, with the short trails of their recent positions.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, oo, sin, sqrt, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.elements import PointElement
from shared.general.gradients import GradientInteraction
from shared.physics.particles import InertiaInteraction
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver, SymplecticSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable

SPRING_CHAIN_SOLVER = SymplecticSolver(dt=0.01)


class PotentialEnergyInteraction(GradientInteraction):
    """Potential energy of the positions of particles.

    Its force on every particle changes its velocity.

    The force `-dU/dx` on every particle, divided by its mass `m`, gives the second derivative of its position,
    `x'' = -dU/dx / m`, with the mass `s.get_value('<inertia>.mass')` of the interaction that holds it. A subclass
    names one particle per label argument and returns the energy from `_get_potential`, or a user passes the energy
    as `potential`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle or particle group.

        potential:
            A function of the namespace that returns the energy, or `None` for a subclass that returns it.

        coordinates:
            The name of the vector state that holds the position of every particle.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`, or
            the labels of the interactions that hold the masses of the first and of the second body of a pair.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        potential: Callable[[SimpleNamespace], object] | None = None,
        coordinates: str | tuple[str, ...] = 'x',
        inertia: str | tuple[str, str] = 'inertia',
    ) -> None:
        super().__init__(label, target=target, coordinates=coordinates, potential=potential, inertia=inertia)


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

        coordinates:
            The name of the vector state that holds the position of the particle.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
        center: npt.ArrayLike = 0.0,
        coordinates: str = 'x',
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label, target=target, coordinates=coordinates, inertia=inertia)
        self.k = k
        self.center = center

    def _get_center(self, s: SimpleNamespace) -> object:
        """Return the center, the hook a subclass overrides to move it."""
        return s.get_value('center')

    def _get_potential(self, s: SimpleNamespace) -> Expression:
        """Return `k * |x - center|**2 / 2`.

        Args:
            s:
                The namespace of the symbols the energy can use.

        Returns:
            energy:
                The potential energy as a symbolic expression.
        """
        position, center = s.get_value(f'{self.target}.{self._get_names()[0]}'), self._get_center(s)
        if not isinstance(center, FreeModuleElement):
            center = vector(SR, [center] * len(position))
        displacement = position - center
        return s.get_value('k') * displacement.dot_product(displacement) / 2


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

        coordinates:
            The name of the vector state that holds the positions of the particles.

        inertia:
            The labels of the interactions that hold the masses of the first and of the second particle.
    """

    def __init__(
        self,
        label: str,
        *,
        first: str,
        second: str,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
        length: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        coordinates: str = 'x',
        inertia: tuple[str, str] = ('inertia', 'inertia'),
    ) -> None:
        super().__init__(label, target=first, coordinates=coordinates, inertia=inertia)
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
        name = self._get_names()[0]
        gap = s.get_value(f'{self.first}.{name}') - s.get_value(f'{self.second}.{name}')
        return s.get_value('k') * (sqrt(gap.dot_product(gap)) - s.get_value('length')) ** 2 / 2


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
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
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
        wave = s.get_value('amplitude') * sin(s.get_value('omega') * s.get_value('time'))
        return s.get_value('center') + vector(SR, [0, wave])


class SpringChainSystem(BaseSystem):
    """Masses joined in a row by springs of zero rest length between two anchors.

    The chain is a discrete string.

    The masses start evenly spaced between the anchors at `0` and `length`, stretched, so the chain carries tension.
    With `pluck`, the masses start on a triangle of that height peaking at the fraction `pluck_at` of the length, the
    pluck of a guitar string. With `amplitude`, the left anchor moves transversally as `amplitude sin(omega t)` and
    sends a transverse wave along the chain. Springs of zero rest length are linear, so the transverse modes are
    independent, with frequencies `2 sqrt(k / m) sin(n pi / (2 (N + 1)))`. The system has the masses `mass_<i>` and
    their positions `mass_<i>.x` in two dimensions, and the interaction `inertia_<i>` holds the mass of `mass_<i>`.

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
    """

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
            components=[*masses, *anchors, *springs, *inertias],
            space=ContinuousSpace(n_dim=2),
        )


SYSTEM = 'spring_chain'
N_MASSES = 15

system = SpringChainSystem(n_masses=N_MASSES, pluck=0.05)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.02)

# %%
# Normal modes
# ------------
# Springs of zero rest length make the transverse motion linear, so each normal mode `sin(n π i / (N + 1))` keeps its
# own amplitude and oscillates at `2 sqrt(k / m) sin(n π / (2 (N + 1)))`. The projections of the heights on the first
# three odd modes, which the symmetric pluck excites, should follow cosines at those frequencies.

heights = np.stack([np.asarray(trajectory.get_values(f'mass_{index}.x'))[:, 1] for index in range(N_MASSES)], axis=1)
sites = np.arange(1, N_MASSES + 1)
times = np.asarray(trajectory.times)
fig, ax = plt.subplots(figsize=(7, 4))
for number in (1, 3, 5):
    mode = np.sin(number * np.pi * sites / (N_MASSES + 1))
    amplitude = heights @ mode / (mode @ mode)
    frequency = 2 * np.sqrt(1.0 / 0.01) * np.sin(number * np.pi / (2 * (N_MASSES + 1)))
    line = ax.plot(times, amplitude, label=f'mode {number}')[0]
    ax.plot(times, amplitude[0] * np.cos(frequency * times), '--', color=line.get_color(), linewidth=0.8)
ax.set_xlabel('time')
ax.set_ylabel('mode amplitude')
ax.set_title('Every mode oscillates at its own frequency (dashed)')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the plucked chain keeps its fundamental mode, and the
# interactions it is built of hold: a potential energy moves a particle by the force over its mass, a harmonic
# potential oscillates about its center, and a spring keeps the energy of two particles.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


check_system(SpringChainSystem(n_masses=N_MASSES, pluck=0.05))
n_masses = 15
plucked = SpringChainSystem(n_masses=n_masses).prepare().simulate(horizon=_horizon(4, 0.1))
heights = np.stack([_series(plucked, f'mass_{index}.x')[0][:, 1] for index in range(n_masses)], axis=1)
mode = np.sin(np.pi * np.arange(1, n_masses + 1) / (n_masses + 1))
amplitude = heights @ mode / (mode @ mode)
frequency = 2 * math.sqrt(1.0 / 0.01) * math.sin(math.pi / (2 * (n_masses + 1)))
np.testing.assert_allclose(amplitude, amplitude[0] * np.cos(frequency * plucked.times), rtol=0, atol=2e-4)
TIGHT = ScipyODESolver(rtol=1e-10, atol=1e-12)
trap = PotentialEnergyInteraction(
    'trap',
    target='ball',
    potential=lambda s: 2.0 * s.get_value('ball.x').dot_product(s.get_value('ball.x')),
)
ball = System(
    components=[PointElement('ball', x=[1.0]), InertiaInteraction('inertia', target='ball', mass=4.0), trap],
    space=ContinuousSpace(n_dim=1),
    solver=TIGHT,
)
run = ball.prepare().simulate(horizon=_horizon(4, 0.1))
np.testing.assert_allclose(run.get_values('ball.x')[:, 0], np.cos(run.times), atol=1e-7)
ball = System(
    components=[
        PointElement('ball', x=[2.0]),
        InertiaInteraction('inertia', target='ball', mass=2.0),
        HarmonicPotentialInteraction('trap', target='ball', k=8.0, center=1.0),
    ],
    space=ContinuousSpace(n_dim=1),
    solver=TIGHT,
)
run = ball.prepare().simulate(horizon=_horizon(3, 0.1))
np.testing.assert_allclose(run.get_values('ball.x')[:, 0], 1.0 + np.cos(2.0 * run.times), atol=1e-6)
pair = System(
    components=[
        PointElement('a', x=[0.0, 0.0], states={"x'": [0.0, 1.0]}),
        PointElement('b', x=[2.0, 0.0]),
        InertiaInteraction('a_inertia', target='a'),
        InertiaInteraction('b_inertia', target='b', mass=2.0),
        SpringInteraction('spring', first='a', second='b', k=3.0, length=1.0, inertia=('a_inertia', 'b_inertia')),
    ],
    space=ContinuousSpace(n_dim=2),
    solver=TIGHT,
)
run = pair.prepare().simulate(horizon=_horizon(5, 0.1))
speeds = [(run.get_values(f"{name}.x'") ** 2).sum(axis=1) for name in 'ab']
distance = np.linalg.norm(run.get_values('a.x') - run.get_values('b.x'), axis=1)
energy = 0.5 * speeds[0] + 0.5 * 2.0 * speeds[1] + 0.5 * 3.0 * (distance - 1.0) ** 2
assert np.allclose(energy, energy[0], rtol=1e-6)
